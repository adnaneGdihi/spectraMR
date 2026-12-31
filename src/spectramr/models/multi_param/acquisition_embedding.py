"""Per-contrast embedding of ``acquisition_vector``, so a mapper can tell which scan each channel is.

The vector is ``[TR s, TE s, TI s, flip rad, b/1000, voxel y, x, z mm, field T, log10 field,
noise_std over scale, echo-train length / 100]``; one MLP is shared by the contrasts. ``extras``
names further entries of :data:`ACQUISITION_EXTRAS`, appended to the vector by the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn

__all__ = ["ACQUISITION_EXTRAS", "ACQUISITION_WIDTH", "AcquisitionEmbedding", "check_extras"]

ACQUISITION_WIDTH = 12
#: Brings every entry to order 1; the noise entry is taken as log10 first.
_SCALE = (0.25, 10.0, 1.0, 0.6, 1.0, 0.5, 0.5, 0.2, 0.3, 1.0, 0.5, 1.0)
_NOISE = 10
#: Name to ``(key of an acquisition_params row, value of a row without it, scaling to order 1)``.
#: A row without ``minutes`` had no contrast agent, so its dose reads 0.
ACQUISITION_EXTRAS: dict[str, tuple[str, float, Callable[[Any], Any]]] = {
    "nex": ("averages", 1.0, torch.log2),
    "contrast_dose": ("contrast_dose_mmol_kg", 0.0, lambda v: v * 10.0),
    "contrast_minutes": ("minutes", 0.0, lambda v: v / 10.0),
}


def check_extras(extras: Sequence[str]) -> tuple[str, ...]:
    if unknown := [n for n in extras if n not in ACQUISITION_EXTRAS]:
        raise ValueError(
            f"acquisition_extras {unknown} are unknown; known {sorted(ACQUISITION_EXTRAS)}"
        )
    if len(set(extras)) != len(extras):
        raise ValueError(f"acquisition_extras repeats a name: {list(extras)}")
    return tuple(extras)


class AcquisitionEmbedding(nn.Module):
    """``[B, N_c, 12]`` to ``[B, N_c * (width + 1), H, W]``: each contrast's code and presence."""

    scale: torch.Tensor

    def __init__(self, width: int = 4, hidden: int = 32, extras: int = 0) -> None:
        super().__init__()
        self.width = width
        self.inputs = ACQUISITION_WIDTH + extras
        self.mlp = nn.Sequential(
            nn.Linear(self.inputs, hidden), nn.ReLU(), nn.Linear(hidden, width)
        )
        self.register_buffer("scale", torch.tensor(_SCALE + (1.0,) * extras), persistent=False)

    def forward(
        self, vectors: torch.Tensor, present: torch.Tensor | None, size: tuple[int, int]
    ) -> torch.Tensor:
        if vectors.dim() != 3 or vectors.shape[-1] != self.inputs:
            raise ValueError(
                f"acquisition_vector must be [B, N_c, {self.inputs}]; got {tuple(vectors.shape)}"
            )
        noise = vectors[..., _NOISE : _NOISE + 1].clamp_min(1e-6).log10()
        x = torch.cat([vectors[..., :_NOISE], noise, vectors[..., _NOISE + 1 :]], dim=-1)
        flag = vectors.new_ones(vectors.shape[:2]) if present is None else present
        flag = flag[..., None]
        code = torch.cat([self.mlp(x * self.scale) * flag, flag], dim=-1)
        return code.flatten(1)[:, :, None, None].expand(-1, -1, *size)
