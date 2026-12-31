"""The networks of a scan policy: who scans next (logits) and what the state is worth (value)."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from spectramr.core.fp32_precision import autocast_off
from spectramr.models.blocks.cached_transformer import CachedDecoder
from spectramr.models.registry import get_model_class

from .scan_history import ScanSetEncoder

__all__ = ["POLICY_NETWORKS", "AgentNets", "register_policy_network"]

#: Pixels a side of a patch of ``patch_transformer``; the schema makes ``image_size`` a multiple.
_PATCH = 8
#: ``build(in_channels, actions, image_size, hidden_dim) -> module(planes, mask) -> [B, actions]``.
POLICY_NETWORKS: dict[str, Callable[..., nn.Module]] = {}


def register_policy_network(name: str) -> Callable[[Callable], Callable]:
    def add(build: Callable) -> Callable:
        if POLICY_NETWORKS.setdefault(name, build) is not build:
            raise ValueError(f"policy network {name!r} is registered twice")
        return build

    return add


@register_policy_network("rl_acquisition_agent")
def acquisition_agent(
    in_channels: int, actions: int, image_size: int, hidden_dim: int, *, dueling: bool = True
) -> nn.Module:
    """The registered Q network with its outputs read as action logits (``actions`` 1: a value).
    Its last layer starts at zero, so the policy starts uniform and the value at 0."""
    net = get_model_class("rl_acquisition_agent")(
        in_channels=in_channels, image_size=image_size, hidden_dim=hidden_dim,
        action_space=actions, dueling_dqn=dueling and actions > 1,
    )  # fmt: skip
    for name in ("value_stream", "advantage_stream", "q_head"):
        if (head := getattr(net, name, None)) is not None:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
    return net


@register_policy_network("patch_transformer")
class PatchTransformer(nn.Module):
    """Attention over patches of the state planes and one decision token; it starts at zero. Its logits
    have no separate value, so ``dueling`` changes nothing."""

    def __init__(
        self, in_channels: int, actions: int, image_size: int, hidden_dim: int, *, dueling: bool = True
    ) -> None:
        super().__init__()
        width = max(8, hidden_dim - hidden_dim % 4)
        self.embed = nn.Conv2d(in_channels + 1, width, _PATCH, stride=_PATCH)
        cells = (image_size // _PATCH) ** 2
        self.place = nn.Parameter(torch.randn(1, cells + 1, width) * 0.02)
        self.decoder = CachedDecoder(width, depth=3, heads=4)
        self.head = nn.Linear(width, actions)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, planes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        cells = self.embed(torch.cat([planes, mask], dim=1)).flatten(2).transpose(1, 2)
        asked = cells.new_zeros(len(cells), 1, cells.shape[2])
        out, _ = self.decoder(torch.cat([asked, cells], dim=1) + self.place)
        return self.head(out[:, 0])


class AgentNets(nn.Module):
    """``forward(planes, mask) -> (logits [B, A], value [B])``, and with ``settings = (families,
    parameters)`` also the mean and log std of each family's settings ``[B, F, 2, D]``.
    ``history``: the networks also read the set of scans had (:mod:`.scan_history`), with ``further``
    columns of this arm. Always in fp32, so an episode and the update on it see the same policy."""

    def __init__(
        self,
        name: str,
        in_channels: int,
        actions: int,
        image_size: int,
        hidden: int,
        settings: tuple[int, int] | None = None,
        history: bool = False,
        further: int = 0,
    ):
        super().__init__()
        build = POLICY_NETWORKS[name]
        self.history = ScanSetEncoder(further=further) if history else None
        if self.history is not None:
            in_channels += self.history.out_channels
        self.policy = build(in_channels, actions, image_size, hidden)
        self.critic = build(in_channels, 1, image_size, hidden)
        #: Rollouts collected; checkpointed with the weights so a resume draws new actions.
        self.register_buffer("rollouts", torch.zeros((), dtype=torch.long))
        self.shape = settings or (0, 0)
        self.settings = None
        if settings is not None:
            outputs = settings[0] * 2 * settings[1]
            self.settings = build(in_channels, outputs, image_size, hidden, dueling=False)

    def forward(
        self, planes: torch.Tensor, mask: torch.Tensor, history: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, ...]:
        with autocast_off(planes):
            return self._decide(planes, mask, history)

    def _decide(
        self, planes: torch.Tensor, mask: torch.Tensor, history: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        if self.history is not None:
            if history is None:
                raise ValueError("these networks read the scans had: pass history")
            code = self.history(history)[:, :, None, None].expand(-1, -1, *planes.shape[-2:])
            planes = torch.cat([planes, code], dim=1)
        out = (self.policy(planes, mask), self.critic(planes, mask)[:, 0])
        if self.settings is None:
            return out
        families, params = self.shape
        return (*out, self.settings(planes, mask).view(-1, families, 2, params))
