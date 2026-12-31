"""A latent prior over lesion shapes: coefficient fields of a reaction-diffusion equation.

The equation, stepper and face coefficients are those of ``spectramr_io.tumour_growth``; the network
only draws ``D``'s scale and the reaction ``(r0 + r1 u) u (1 - u)`` from a latent and the anatomy.
Fitted to one time point of 2-D slices: it learns shape, not speed, and a slice is not a 3-D tumour.
The time scale is tied to the published proliferation rate.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any, Protocol, cast

import torch
from torch import nn
from torch.nn import functional as F

from spectramr.core.native_extension import extension_submodule
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

__all__ = ["CELL_MM", "D_GREY", "D_WHITE", "GRID", "RHO", "LesionGrowthPrior", "compartments"]

GRID, CELL_MM = 64, 2.0
#: 1/day and mm^2/day, ``tumour_growth.GrowthParams``.
RHO, D_GREY, D_WHITE = 0.012, 0.048, 0.24
#: Bounds of the fields: ``log D`` scale, ``log r0 / RHO`` and ``r1 / RHO``.
LOG_D, LOG_R, R1 = 0.7, 1.0, 2.0
#: The densest the rim and core levels may be, and the density that bounds the whole lesion.
WHOLE = 0.16
_SNAPSHOTS, _STEPS = 25, 12
#: Days per step, stable for the largest fields.
DT = 0.9 / (2 * D_WHITE * math.exp(LOG_D) * (2 / CELL_MM**2) + RHO * (math.exp(LOG_R) + R1))


def _library() -> tuple[Any, Any]:
    user = "lesion_growth_prior needs a spectramr_io with growth coefficient fields"
    return (
        extension_submodule(user, "growth_step", ("Step", "advance_torch")),
        extension_submodule(user, "tumour_growth", ("face_coefficients",)),
    )


def compartments(mask: torch.Tensor) -> torch.Tensor:
    """``(B, 3, GRID, GRID)`` whole, rim-or-core and core of BraTS masks ``(B, 1, H, W)`` at 1 mm,
    codes 63 core, 127 oedema, 255 rim as luma / 255, sampled every second pixel and centred on the
    box of the lesion."""
    codes = (mask[:, 0, ::2, ::2] * 255).round()
    core = codes == 63
    found = torch.stack([codes > 0, core | (codes == 255), core], 1).float()
    centre = []
    for axis in (1, 2):  # rows, then columns
        line = found[:, 0].amax(3 - axis)
        where = torch.arange(line.shape[1], device=mask.device).expand_as(line)
        first = torch.where(line > 0, where, line.shape[1]).amin(1)
        last = torch.where(line > 0, where, -1).amax(1)
        centre.append(torch.div(first + last, 2, rounding_mode="floor"))
    padded = F.pad(found, (GRID // 2,) * 4)
    offsets = torch.arange(GRID, device=mask.device)
    b = torch.arange(len(mask), device=mask.device)[:, None, None]
    rows = (centre[0][:, None] + offsets)[:, :, None]
    cols = (centre[1][:, None] + offsets)[:, None, :]
    return padded.movedim(1, -1)[b, rows, cols].movedim(-1, 1)


class _LatentNet(Protocol):
    """What the methods the 3-D prior borrows read."""

    encoder: nn.Sequential
    level_logits: nn.Parameter
    prior_mean: torch.Tensor
    prior_chol: torch.Tensor


@register_model(
    name="lesion_growth_prior",
    training_mode="reconstruction",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    requires_paired_data=False,
)
class LesionGrowthPrior(nn.Module, IGenerator):
    """Input ``(B, 4, GRID, GRID)``: the three compartments and ``D / D_WHITE`` of the anatomy
    (0 where no cell goes; the centre is white matter). Output: the soft compartments grown."""

    prior_mean: torch.Tensor
    prior_chol: torch.Tensor

    #: Masks and anatomy on a fixed grid, not an image batch.
    synthetic_forward_probe_skip = frozenset({"forward"})
    #: The crop the fields are drawn on, and the proliferation rate they multiply.
    anatomy_grid, cell_mm, rate = GRID, CELL_MM, RHO

    def __init__(self, in_channels: int = 4, out_channels: int = 3, latent: int = 16) -> None:
        super().__init__()
        if (in_channels, out_channels) != (4, 3):
            raise ValueError("lesion_growth_prior has 4 input and 3 output channels")
        self.latent = latent
        channels = (4, 16, 32, 64, 64)
        self.encoder = nn.Sequential(
            *[
                layer
                for a, b in pairwise(channels)
                for layer in (nn.Conv2d(a, b, 3, stride=2, padding=1), nn.SiLU())
            ],
            nn.Flatten(),
            nn.Linear(64 * (GRID // 16) ** 2, 2 * latent),
        )
        #: 16 x 16 fields over 128 mm: nothing finer than 8 mm is drawn.
        self.anatomy = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=4, padding=2), nn.SiLU(), nn.Conv2d(16, 16, 3, padding=1)
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(16 + latent, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 3, 3, padding=1),
        )
        last = cast(nn.Conv2d, self.decoder[-1])
        nn.init.zeros_(last.weight)  # starts at Fisher-KPP
        nn.init.zeros_(cast(torch.Tensor, last.bias))
        # Rim at 0.8 and core at 0.95, the knots of tumour_growth.
        self.level_logits = nn.Parameter(torch.tensor([1.33, 1.33]))
        self.register_buffer("prior_mean", torch.zeros(latent))
        self.register_buffer("prior_chol", torch.eye(latent))

    def levels(self: _LatentNet) -> torch.Tensor:
        """The densities of the whole lesion, rim and core."""
        a, b = torch.sigmoid(self.level_logits).unbind()
        rim = WHOLE + (0.97 - WHOLE) * a
        return torch.stack([rim.new_tensor(WHOLE), rim, rim + (0.99 - rim) * b])

    def encode(self: _LatentNet, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x).chunk(2, dim=1)

    def fields(self, z: torch.Tensor, anatomy: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """``D``'s scale, ``r0`` and ``r1`` ``(B, GRID, GRID)`` of latents ``z`` in ``anatomy``."""
        local = self.anatomy(anatomy)
        spread = z[:, :, None, None].expand(-1, -1, *local.shape[-2:])
        raw = self.decoder(torch.cat([local, spread], 1))
        raw = F.interpolate(raw, size=anatomy.shape[-2:], mode="bilinear", align_corners=False)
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
        cells of whole lesion: density ``(B, GRID, GRID)`` and its day ``(B,)``."""
        steps, growth = _library()
        d = anatomy[:, 0] * D_WHITE * d_scale
        faces = growth.face_coefficients(d, CELL_MM, CELL_MM)
        offset = (torch.arange(GRID, device=d.device) - GRID // 2) * CELL_MM
        r2 = offset[:, None] ** 2 + offset[None] ** 2
        u = torch.where((r2 <= 36.0) & (d > 0), torch.exp(-r2 / 8.0), 0.0)
        step = steps.Step(_STEPS, DT, r0, False, 1.0, 0.0, 0, r1)
        seen = []
        for _ in range(_SNAPSHOTS):
            u = steps.advance_torch(u, faces, step)
            seen.append(u)
        stack = torch.stack(seen, 1)
        area = (stack > WHOLE).sum((-2, -1))
        at = (area - target[:, None]).abs().argmin(1)
        picked = stack.gather(1, at[:, None, None, None].expand(-1, 1, GRID, GRID))[:, 0]
        return picked, (at + 1) * _STEPS * DT

    def soft(self, density: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
        return torch.sigmoid((density[:, None] - self.levels()[None, :, None, None]) / temperature)

    def forward(
        self, x: torch.Tensor, noise: torch.Tensor | None = None, *, posterior: bool = False
    ) -> Any:
        """``noise`` ``(B, latent)`` samples the posterior; without it the mean is used."""
        if x.shape[1:] != (4, GRID, GRID):
            raise ValueError(f"lesion_growth_prior needs (B, 4, {GRID}, {GRID}), got {x.shape}")
        mu, logvar = self.encode(x)
        z = mu if noise is None else mu + noise * torch.exp(0.5 * logvar)
        anatomy = x[:, 3:]
        density, _ = self.grow(anatomy, *self.fields(z, anatomy), x[:, 0].sum((-2, -1)))
        out = self.soft(density)
        return (out, mu, logvar) if posterior else out

    @torch.no_grad()
    def fit_prior(self: _LatentNet, mu: torch.Tensor, logvar: torch.Tensor) -> None:
        """Gaussian of the aggregate posterior of the training masks, from which shapes are drawn."""
        cov = torch.cov(mu.T.double()) + torch.diag(logvar.exp().mean(0).double())
        self.prior_mean.copy_(mu.mean(0))
        self.prior_chol.copy_(torch.linalg.cholesky(cov).to(mu.dtype))

    def draw(self: _LatentNet, noise: torch.Tensor) -> torch.Tensor:
        """Latents of standard normal ``noise`` ``(B, latent)``."""
        return self.prior_mean + noise @ self.prior_chol.T

    def generate(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.forward(x)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (input_shape[0], 3, GRID, GRID)

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def name(self) -> str:
        return "lesion_growth_prior"
