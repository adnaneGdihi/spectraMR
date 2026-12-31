"""The latent prior over lesion shapes of :mod:`lesion_growth_prior`, with 3-D coefficient fields.

The network draws ``D``'s scale and the reaction ``(r0 + r1 u) u (1 - u)`` on a 2 mm lattice around
the seed, from a latent and ``D`` of the anatomy there; the equation is that of
``spectramr_io.tumour_growth``. No measured 3-D masks are behind it: it is trained on SIMULATED
ones (``scripts/data/scanner_twin/train_lesion_prior.py --synthetic``), one checkpoint per anatomy.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from spectramr.core.native_extension import extension_submodule
from spectramr.models.generators.lesion_growth_prior import (
    D_WHITE,
    LOG_D,
    LOG_R,
    R1,
    RHO,
    WHOLE,
    LesionGrowthPrior,
)
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

__all__ = ["CELL_MM_3D", "GRID_3D", "LesionGrowthPrior3d"]

GRID_3D, CELL_MM_3D = 48, 2.0
_SNAPSHOTS, _STEPS = 25, 12
#: Days per step, stable in plane for the largest fields; z takes its own substep.
DT = 0.9 / (2 * D_WHITE * math.exp(LOG_D) * (2 / CELL_MM_3D**2) + RHO * (math.exp(LOG_R) + R1))


def _part(module: str, names: tuple[str, ...]) -> Any:
    user = f"lesion_growth_prior_3d needs a spectramr_io with {module}"
    return extension_submodule(user, module, names)


@register_model(
    name="lesion_growth_prior_3d",
    training_mode="reconstruction",
    spatial_dims=(3,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    requires_paired_data=False,
)
class LesionGrowthPrior3d(nn.Module, IGenerator):
    """Input ``(B, 4, G, G, G)``: the three compartments and ``D / D_WHITE`` of the anatomy (0 where
    no cell goes; the centre takes cells), ``G`` = :data:`GRID_3D`. Output: the soft compartments
    grown."""

    prior_mean: torch.Tensor
    prior_chol: torch.Tensor

    #: Masks and anatomy on a fixed grid, not an image batch.
    synthetic_forward_probe_skip = frozenset({"forward"})
    anatomy_grid, cell_mm, rate = GRID_3D, CELL_MM_3D, RHO

    levels = LesionGrowthPrior.levels
    encode = LesionGrowthPrior.encode
    draw = LesionGrowthPrior.draw
    fit_prior = LesionGrowthPrior.fit_prior

    def __init__(self, in_channels: int = 4, out_channels: int = 3, latent: int = 16) -> None:
        super().__init__()
        if (in_channels, out_channels) != (4, 3):
            raise ValueError("lesion_growth_prior_3d has 4 input and 3 output channels")
        self.latent = latent
        channels = (4, 8, 16, 32, 32)
        self.encoder = nn.Sequential(
            *[
                layer
                for a, b in pairwise(channels)
                for layer in (nn.Conv3d(a, b, 3, stride=2, padding=1), nn.SiLU())
            ],
            nn.Flatten(),
            nn.Linear(32 * (GRID_3D // 16) ** 3, 2 * latent),
        )
        #: 12^3 fields over 96 mm: nothing finer than 8 mm is drawn.
        self.anatomy = nn.Sequential(
            nn.Conv3d(1, 8, 5, stride=4, padding=2), nn.SiLU(), nn.Conv3d(8, 8, 3, padding=1)
        )
        self.decoder = nn.Sequential(
            nn.Conv3d(8 + latent, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(32, 3, 3, padding=1),
        )
        last = cast(nn.Conv3d, self.decoder[-1])
        nn.init.zeros_(last.weight)  # starts at Fisher-KPP
        nn.init.zeros_(cast(torch.Tensor, last.bias))
        self.level_logits = nn.Parameter(torch.tensor([1.33, 1.33]))
        self.register_buffer("prior_mean", torch.zeros(latent))
        self.register_buffer("prior_chol", torch.eye(latent))

    def fields(self, z: torch.Tensor, anatomy: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """``D``'s scale, ``r0`` and ``r1`` ``(B, G, G, G)`` of latents ``z`` in ``anatomy``."""
        local = self.anatomy(anatomy)
        spread = z[:, :, None, None, None].expand(-1, -1, *local.shape[-3:])
        raw = self.decoder(torch.cat([local, spread], 1))
        raw = F.interpolate(raw, size=anatomy.shape[-3:], mode="trilinear", align_corners=False)
        d, r0, r1 = torch.tanh(raw).unbind(1)
        return torch.exp(LOG_D * d), RHO * torch.exp(LOG_R * r0), RHO * R1 * r1

    @staticmethod
    def grow(
        anatomy: torch.Tensor,
        d_scale: torch.Tensor,
        r0: torch.Tensor,
        r1: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Grown from a 2 mm seed at the centre, read at the first snapshot closest to ``target``
        cells of whole lesion: density ``(B, G, G, G)`` and its day ``(B,)``."""
        steps = _part("growth_step", ("Step", "advance_torch"))
        growth = _part("tumour_growth", ("face_coefficients",))
        d = anatomy[:, 0] * D_WHITE * d_scale
        faces = growth.face_coefficients(d, CELL_MM_3D, CELL_MM_3D, CELL_MM_3D)
        offset = (torch.arange(GRID_3D, device=d.device) - GRID_3D // 2) * CELL_MM_3D
        r2 = offset[:, None, None] ** 2 + offset[:, None] ** 2 + offset**2
        u = torch.where((r2 <= 36.0) & (d > 0), torch.exp(-r2 / 8.0), 0.0)
        step = steps.Step(_STEPS, DT, r0, False, 1.0, 0.0, 1, r1)
        seen = []
        for _ in range(_SNAPSHOTS):  # checkpointed: 300 steps of a batch do not fit otherwise
            u = (
                checkpoint(steps.advance_torch, u, faces, step, use_reentrant=False)
                if torch.is_grad_enabled()
                else steps.advance_torch(u, faces, step)
            )
            seen.append(u)
        stack = torch.stack(seen, 1)
        size = (stack > WHOLE).sum((-3, -2, -1))
        at = (size - target[:, None]).abs().argmin(1)
        picked = stack[torch.arange(len(at), device=at.device), at]
        return picked, (at + 1) * _STEPS * DT

    def soft(self, density: torch.Tensor, temperature: float = 0.02) -> torch.Tensor:
        """Sharper than in 2-D: the background of a volume is 40 times that of a slice, and at 0.05
        its soft cells outweigh the lesion."""
        levels = self.levels()[None, :, None, None, None]
        return torch.sigmoid((density[:, None] - levels) / temperature)

    def forward(
        self, x: torch.Tensor, noise: torch.Tensor | None = None, *, posterior: bool = False
    ) -> Any:
        """``noise`` ``(B, latent)`` samples the posterior; without it the mean is used."""
        if x.shape[1:] != (4, GRID_3D, GRID_3D, GRID_3D):
            raise ValueError(f"lesion_growth_prior_3d needs (B, 4, {GRID_3D}^3), got {x.shape}")
        mu, logvar = self.encode(x)
        z = mu if noise is None else mu + noise * torch.exp(0.5 * logvar)
        anatomy = x[:, 3:]
        density, _ = self.grow(anatomy, *self.fields(z, anatomy), x[:, 0].sum((-3, -2, -1)))
        out = self.soft(density)
        return (out, mu, logvar) if posterior else out

    @torch.no_grad()
    def fields_on(
        self,
        d: torch.Tensor,
        spacing: tuple[float, float, float],
        site: tuple[int, int, int],
        noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``D``'s scale, ``r0 / RHO`` and ``r1 / RHO`` on the grid of ``d`` (``D / D_WHITE``, ``(z, y, x)``)
        around cell ``site``, for the latent of ``noise``; the published rates outside the lattice."""
        sample = _part("lesion_carry", ("sample_density",)).sample_density
        centre = [i * h for i, h in zip(site, spacing, strict=True)]
        offset = (torch.arange(GRID_3D, device=d.device) - GRID_3D // 2) * CELL_MM_3D
        z, y, x = (offset + c for c in centre)
        crop = sample(d, (0.0, 0.0, 0.0), spacing, x, y[:, None], z[:, None, None])
        d_scale, r0, r1 = self.fields(self.draw(noise), crop[None, None])
        # As differences from neutral: zero outside the lattice then means the published rates.
        parts = (d_scale[0].log(), r0[0] / RHO - 1, r1[0] / RHO)
        low = [c - GRID_3D // 2 * CELL_MM_3D for c in centre]
        cells = (CELL_MM_3D,) * 3
        z, y, x = (
            torch.arange(n, device=d.device) * h for n, h in zip(d.shape, spacing, strict=True)
        )
        a, b, c = (sample(p, low, cells, x, y[:, None], z[:, None, None]) for p in parts)
        return a.exp(), 1 + b, c

    def generate(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.forward(x)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (input_shape[0], 3, GRID_3D, GRID_3D, GRID_3D)

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def name(self) -> str:
        return "lesion_growth_prior_3d"
