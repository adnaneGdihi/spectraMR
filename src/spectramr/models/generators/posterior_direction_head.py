"""Posterior directions from noisy repetitions, on a frozen conditional-mean network.

With repetitions ``y_k = x + d_k + n_k`` whose ``d_k + n_k`` are zero-mean and
independent across ``k``, and residuals ``e_k = y_k - mu(y_1)`` for ``k = 2, 3``,

    E[e_2 e_3^H | y_1] = Cov(x | y_1) + (bias of mu)(bias of mu)^H,

so for orthonormal fields ``w_j(y_1)`` the cross products
``Re[(w_j^H e_2) conj(w_j^H e_3)]`` are unbiased for the error energy of ``mu``
along ``w_j``, and ``Re<e_2, e_3>`` for its total. Maximising the first trains the
directions (Ky Fan); their ratio on repetitions nothing read is the captured
fraction. Neither needs a clean image or a noise level.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.config.schemas.child_node import ChildNode
from spectramr.core.metrics.coil_manifold import as_complex_coils
from spectramr.models.child_slots import ChildSlot
from spectramr.models.construction.child_builder import build_child
from spectramr.models.registry import register_model

LOSS_KEY = "loss_direction_capture"
_COMPLEX_UNET = ChildNode(type="complex_unet")


def _flat(kspace: torch.Tensor, name: str) -> torch.Tensor:
    """Interleaved ``[B, 2C, H, W]`` as complex ``[B, C * H * W]``."""
    return as_complex_coils(kspace.float(), name=name).flatten(1)


def cross_capture(
    basis: torch.Tensor, second: torch.Tensor, third: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(per-direction cross products [B, r], total cross product [B])``.

    ``basis`` is ``[B, N, r]`` with orthonormal columns; ``second`` and ``third``
    are the two residuals as complex ``[B, N]``.
    """
    a = torch.einsum("bnr,bn->br", basis.conj(), second)
    b = torch.einsum("bnr,bn->br", basis.conj(), third)
    return (a * b.conj()).real, (second * third.conj()).real.sum(1)


@register_model(
    name="posterior_direction_head",
    training_mode="reconstruction",
    spatial_dims=(2,),
    input_domain="kspace",
    output_domain="kspace",
    accepts_complex=True,
    expects_real_imag_interleaved=True,
)
class PosteriorDirectionHead(nn.Module):
    """Returns the frozen mean; trains ``rank`` orthonormal direction fields beside it.

    Args:
        in_channels: Real channels of the input (``2 * coils``, interleaved).
        out_channels: Must equal ``in_channels`` (the output is the mean).
        rank: Number of directions.
        mean: ``{type, params}`` of the mean network, built ``in_channels -> out_channels``;
            the strategy loads its trained weights from ``model.warm_start.mean_checkpoint``.
        direction: ``{type, params}`` of the network that maps the input to the directions,
            built ``in_channels -> rank * in_channels``.
    """

    auxiliary_loss_keys = frozenset({LOSS_KEY})
    child_slots: ClassVar[Mapping[str, ChildSlot]] = {
        "mean": ChildSlot(forced=frozenset({"in_channels", "out_channels"})),
        "direction": ChildSlot(forced=frozenset({"in_channels", "out_channels"})),
    }

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rank: int = 4,
        mean: ChildNode | Mapping[str, Any] = _COMPLEX_UNET,
        direction: ChildNode | Mapping[str, Any] = _COMPLEX_UNET,
    ) -> None:
        super().__init__()
        if in_channels != out_channels or in_channels % 2:
            raise ValueError(
                "posterior_direction_head returns the mean of interleaved coil k-space: "
                f"in_channels must be even and equal out_channels, got {in_channels}, {out_channels}"
            )
        if rank < 1:
            raise ValueError(f"rank must be at least 1, got {rank}")
        self.rank = rank
        self.mean_net = build_child(
            PosteriorDirectionHead, "mean", mean, forced={"in_channels": in_channels, "out_channels": out_channels}
        )
        self.direction_net = build_child(
            PosteriorDirectionHead,
            "direction",
            direction,
            forced={"in_channels": in_channels, "out_channels": rank * in_channels},
        )
        for parameter in self.mean_net.parameters():
            parameter.requires_grad = False
        self._aux: dict[str, torch.Tensor] = {}

    def train(self, mode: bool = True) -> PosteriorDirectionHead:
        """The mean network stays in eval mode: it is the estimator being described."""
        super().train(mode)
        self.mean_net.eval()
        return self

    def auxiliary_losses(self) -> dict[str, torch.Tensor]:
        """The capture objective of the latest training forward."""
        return dict(self._aux)

    def basis(self, x: torch.Tensor) -> torch.Tensor:
        """Orthonormal directions ``[B, N, rank]`` (complex), a function of ``x`` alone."""
        raw = self.direction_net(x).float()
        fields = as_complex_coils(raw, name="directions").reshape(x.shape[0], self.rank, -1)
        return torch.linalg.qr(fields.transpose(1, 2), mode="reduced").Q

    def _capture(
        self, x: torch.Tensor, mean: torch.Tensor, second: torch.Tensor, third: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        centre = _flat(mean, "mean")
        return cross_capture(
            self.basis(x), _flat(second, "second") - centre, _flat(third, "third") - centre
        )

    def forward(
        self, x: torch.Tensor, repetition_pair: torch.Tensor | None = None, **kwargs: Any
    ) -> torch.Tensor:
        """The frozen mean of ``x``; in training, also stamp the capture objective.

        ``repetition_pair`` is two further repetitions concatenated on the channel axis.
        """
        del kwargs
        with torch.no_grad():
            mean = self.mean_net(x)
        self._aux = {}
        if self.training:
            if repetition_pair is None or repetition_pair.shape[1] != 2 * x.shape[1]:
                raise ValueError(
                    "posterior_direction_head trains on two repetitions beside the input "
                    "(`repetition_pair`); set data.n2n_pairing: direction_pair."
                )
            second, third = repetition_pair.chunk(2, dim=1)
            captured, _ = self._capture(x, mean, second, third)
            # Normalised by the input's energy per coefficient: a weight that depends
            # on y_1 only, so the objective stays unbiased for the directions.
            scale = _flat(x, "input").abs().square().mean(1)
            self._aux[LOSS_KEY] = -(captured.sum(1) / scale).mean()
        return mean

    @torch.no_grad()
    def direction_report(
        self, x: torch.Tensor, second: torch.Tensor, third: torch.Tensor
    ) -> dict[str, float]:
        """Captured and total error energy per pixel from two repetitions nothing read."""
        captured, total = self._capture(x, self.mean_net(x), second, third)
        pixels = x.shape[-2] * x.shape[-1]
        return {
            "val_rep_direction_captured": (captured.sum(1) / pixels).mean().item(),
            "val_rep_direction_total": (total / pixels).mean().item(),
        }
