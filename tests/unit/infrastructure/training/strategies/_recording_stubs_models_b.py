"""Stand-ins and batch fields for the disentangled, flow, volume and acquisition strategies; fills the shared tables."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.models.acquisition.hamiltonian_trajectory_generator import (
    HamiltonianTrajectoryGenerator,
)
from spectramr.models.gans.progressive_discriminator import ProgressiveDiscriminator
from spectramr.models.gans.progressive_gan import ProgressiveGAN
from spectramr.models.generators.disentangled_mri import DisentangledMRI
from spectramr.models.generators.paired_synthesis_generator import PairedSynthesisGenerator

from ._diffusion_golden import B, GoldenStub
from ._diffusion_golden import H as SIZE
from ._strategy_recording_stubs import CRITICS, FIELDS, GENERATORS, REAL

DEPTH = 4


class _FlowStub(GoldenStub):
    """An elementwise affine flow: ``(z, log_det)``."""

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> Any:
        z = x * self.w.exp() + self.w
        return z, (self.w * x[0].numel()).expand(x.shape[0])


class _VolumeStub(GoldenStub):
    """A depth-second volume model with metric-SFC knobs and a displacement head."""

    sfc_beta = 0.0
    sfc_smoothing_sigma = 0.0
    sfc_connectivity = 6
    sfc_cache_dir: str | None = None

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        plane = x[:, 0]
        self.last_displacement = self.w * torch.stack(
            [plane, plane.roll(1, -1), plane.roll(1, -2)], dim=1
        )
        return x * (1 + self.w) + 0.01 * self.w


class _OffGridStub(GoldenStub):
    """Declares it reads samples, so the strategy reaches its own refusal to train."""

    reads_acquisition = True


def _volume(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.rand(B, 1, SIZE, SIZE, DEPTH, generator=gen) * 0.4 - 0.2


GENERATORS.update(flow=_FlowStub, volume=_VolumeStub, offgrid=_OffGridStub)

REAL.update(
    disentangled=lambda m: DisentangledMRI(
        m["in_channels"], m["out_channels"], latent_dim=m.get("latent_dim"), **m["model_kwargs"]
    ),
    hamiltonian=lambda m: HamiltonianTrajectoryGenerator(**m["model_kwargs"]),
    progan=lambda m: ProgressiveGAN(m["in_channels"], m["out_channels"], **m["model_kwargs"]),
    paired_synthesis=lambda m: PairedSynthesisGenerator(
        in_channels=m["in_channels"], out_channels=m["out_channels"]
    ),
)
CRITICS["progan"] = lambda m: ProgressiveDiscriminator(**m["discriminator_component"]["kwargs"])

FIELDS.update(
    contrast=lambda c: ["T1", "T2"],
    volume_input=lambda c: _volume(5),
    volume_target=lambda c: _volume(6),
)
