"""Tokens of a block's value, and the distribution read from the tokens that ask for a block."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["BlockEmbedding", "BlockHead"]

#: Bounds of a predicted log scale: settings that never vary would otherwise drive it to -inf.
_LOG_SCALE = (-5.0, 5.0)


class BlockEmbedding(nn.Module):
    """``value`` and ``known`` (``[B, C, H, W]`` or ``[B, C]``) to ``[B, tokens, width]``."""

    def __init__(self, kind: str, channels: int, patch: int, width: int) -> None:
        super().__init__()
        self.patch = patch if kind == "image" else None
        cells = patch * patch if kind == "image" else 1
        self.project = nn.Linear(2 * channels * cells, width)

    def forward(self, value: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        both = torch.cat([value, known.expand_as(value)], dim=1)
        if self.patch is None:
            return self.project(both)[:, None]
        return self.project(F.pixel_unshuffle(both, self.patch).flatten(2).transpose(1, 2))


class BlockHead(nn.Module):
    """``[B, tokens, width]`` to the parameters of the block's distribution, by ``kind``.

    ``image``: ``mean``, ``log_scale`` ``[B, C, H, W]``. ``vector``: ``logits`` ``[B, K]``, ``mean``,
    ``log_scale`` ``[B, K, C]``. ``faults``: ``logits``, ``mean``, ``log_scale`` ``[B, C]``.
    """

    def __init__(self, kind: str, channels: int, patch: int, width: int, mixtures: int) -> None:
        super().__init__()
        sizes = {
            "image": 2 * channels * patch * patch,
            "vector": mixtures * (1 + 2 * channels),
            "faults": 3 * channels,
        }
        if kind not in sizes:
            raise ValueError(f"block kind {kind!r} is not one of {tuple(sizes)}")
        self.kind, self.channels, self.patch, self.mixtures = kind, channels, patch, mixtures
        self.project = nn.Linear(width, sizes[kind])
        nn.init.normal_(self.project.weight, std=1e-3)
        nn.init.zeros_(self.project.bias)
        if kind == "vector":  # components that start equal would stay equal
            nn.init.normal_(self.project.bias[mixtures : mixtures * (1 + channels)], std=0.5)

    def forward(self, tokens: torch.Tensor, grid: tuple[int, int]) -> dict[str, torch.Tensor]:
        out = self.project(tokens).float()
        if self.kind == "image":
            cells = out.transpose(1, 2).unflatten(2, grid)
            mean, log_scale = F.pixel_shuffle(cells, self.patch).chunk(2, dim=1)
            return {"mean": mean, "log_scale": log_scale.clamp(*_LOG_SCALE)}
        out = out[:, 0]
        if self.kind == "faults":
            logits, mean, log_scale = out.chunk(3, dim=1)
        else:
            k = self.mixtures
            logits, rest = out[:, :k], out[:, k:]
            mean, log_scale = rest.unflatten(1, (2, k, self.channels)).unbind(1)
        return {"logits": logits, "mean": mean, "log_scale": log_scale.clamp(*_LOG_SCALE)}

    def choose(
        self, parts: dict[str, torch.Tensor], sample: bool, generator: torch.Generator | None
    ) -> torch.Tensor:
        """One value of the distribution, in the model's units."""
        mean, scale = parts["mean"], parts["log_scale"].exp()
        if self.kind == "vector":
            logits = parts["logits"]
            if sample:
                at = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            else:
                at = logits.argmax(-1, keepdim=True)
            at = at[..., None].expand(-1, 1, self.channels)
            mean, scale = mean.gather(1, at)[:, 0], scale.gather(1, at)[:, 0]
            if sample:
                noise = torch.randn(mean.shape, device=mean.device, generator=generator)
                mean = mean + scale * noise
            return mean
        if sample:
            u = torch.rand(mean.shape, device=mean.device, generator=generator) - 0.5
            mean = mean - scale * u.sign() * torch.log1p(-2.0 * u.abs().clamp_max(0.4999))
        if self.kind == "faults":
            mean = mean.clamp_min(0.0)  # a strength is a size
            chance = parts["logits"].sigmoid()
            edge = (
                torch.rand(chance.shape, device=chance.device, generator=generator)
                if sample
                else 0.5
            )
            return mean * (chance > edge)
        return mean
