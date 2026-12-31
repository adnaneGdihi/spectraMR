"""Stand-ins and batch fields for strategies that need their own shapes; fills the shared tables."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.subject_keys import SLICE_PROFILE_RATIO_KEY, SLICE_PROFILE_Z_AXIS_KEY
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.generators.mrf_models import ScannerTimeReparam
from spectramr.models.operator_id.bch_conditioner import BCHOperatorConditioner

from ._diffusion_golden import B, GoldenStub
from ._diffusion_golden import H as SIZE
from ._strategy_recording_stubs import FIELDS, GENERATORS, REAL, _rand

#: Depth of the volumes, temporal encodes, frames and coils of the flow items.
DEPTH, ENCODES, FRAMES, COILS = 8, 4, 2, 4


class _EmbeddingVectorStub(GoldenStub):
    """A ``[B, D]`` projection, as a contrastive encoder returns."""

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        flat = x.flatten(1)[:, :16]
        return flat * (1 + self.w) + self.w * flat.roll(1, dims=-1)


class _ScorePairStub(GoldenStub):
    """A joint score over the image and the acquisition vector."""

    def forward(self, x: torch.Tensor, sigma: Any = None, c: Any = None) -> Any:
        return x * (1 + self.w), c * (1 + self.w)


class _ManifoldStub(GoldenStub):
    """A shifted gain: a tangent field over manifold points, or a navigator."""

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        return x * (1 + self.w) + 0.01 * self.w


class _CoilSumStub(GoldenStub):
    """``(kspace, mask, coil_maps)`` to one image per encode and frame."""

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        return x.sum(dim=-3) * (1 + self.w)


class _CoilImageStub(GoldenStub):
    """Flattened multi-contrast measurements ``[B, C, 1, N]`` to images ``[B, C, H, W]``."""

    def forward(self, x: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        y = x.reshape(x.shape[0], x.shape[1], SIZE, SIZE)
        return y.abs() * (1 + self.w) + 0.01 * self.w


class _FiducialStub(GoldenStub):
    """A corrected image from the corrupted one and the corrupted fiducial."""

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        return x * (1 + self.w) + self.w * kwargs["corrupted_fiducial"].mean()


GENERATORS.update(
    vector=_EmbeddingVectorStub,
    score_pair=_ScorePairStub,
    manifold=_ManifoldStub,
    coil_sum=_CoilSumStub,
    coil_image=_CoilImageStub,
    navigator=_ManifoldStub,
    fiducial=_FiducialStub,
)


REAL.update(
    bch=lambda m: BCHOperatorConditioner(**m["model_kwargs"]),
    scanner_time=lambda m: ScannerTimeReparam(**m["model_kwargs"]),
)


def _kspace(channels: int, seed: int) -> torch.Tensor:
    return fft2c(_rand(B, channels, SIZE, SIZE, seed=seed) + 0j)


def _flow(seed: int) -> torch.Tensor:
    shape = (B, ENCODES, FRAMES, COILS, SIZE, SIZE)
    return torch.complex(_rand(*shape, seed=seed), _rand(*shape, seed=seed + 1)) - 0.5


def _pairs(seed: int) -> torch.Tensor:
    """Single-coil k-space as the Re/Im pairs the loader serves."""
    k = _kspace(1, seed)
    return torch.cat([k.real, k.imag], dim=1)


def _spd(n: int) -> torch.Tensor:
    a = _rand(B, n, n, seed=11) - 0.5
    return a @ a.transpose(-1, -2) / n + torch.eye(n)


def _volume(seed: int) -> torch.Tensor:
    return _rand(B, 1, SIZE, SIZE, DEPTH, seed=seed)


#: ``input`` and ``target`` by strategy, for the ones whose shape the shared batch cannot make.
_INPUTS = {
    "GuidedSuperResolutionStrategy": lambda: _volume(1),
    "slice_to_volume": lambda: _volume(1),
    "IBActiveAcquisitionStrategy": lambda: _pairs(1),
    "operator_id_bch": lambda: _pairs(1),
    "CrossScannerMRFHarmonisationStrategy": lambda: _rand(B, SIZE, seed=1),
    "PhaseContrastReconStrategy": lambda: _flow(1),
    "RiemannianDFCDiffusionStrategy": lambda: _spd(8),
    # One solver item without a batch dim: eight echoes.
    "SolverItemsStrategy": lambda: _rand(1, 8, SIZE, SIZE, seed=1),
}
_TARGETS = {
    "GuidedSuperResolutionStrategy": lambda: _volume(2),
    "slice_to_volume": lambda: _volume(2),
    "IBActiveAcquisitionStrategy": lambda: _pairs(2),
    "operator_id_bch": lambda: _pairs(2),
    "CrossScannerMRFHarmonisationStrategy": lambda: _rand(B, SIZE, seed=2),
    "HeteroscedasticGANStrategy": lambda: _rand(B, 1, SIZE, SIZE, seed=2),
    # (T1, T2, M0, B0, B1) of one tissue per sample, times in seconds.
    "RiemannianMRFDiffusionStrategy": lambda: torch.tensor(
        [[1.2, 0.08, 0.9, 0.1, 1.0], [0.8, 0.05, 0.7, -0.2, 1.1]]
    ),
    # (PD, T1, T2) maps, T1 and T2 in seconds.
    "RiemannianBlochDiffusionStrategy": lambda: torch.cat(
        [
            _rand(B, 1, SIZE, SIZE, seed=2) * 0.5 + 0.5,
            _rand(B, 1, SIZE, SIZE, seed=3) + 0.8,
            _rand(B, 1, SIZE, SIZE, seed=4) * 0.1 + 0.05,
        ],
        dim=1,
    ),
}


def _by_strategy(table: dict[str, Any]) -> Any:
    return lambda c: table[str(c.training.strategy_class).rpartition(".")[2]]()


def _disk_grid(config: Any) -> torch.Tensor:
    axis = torch.linspace(-0.9, 0.9, SIZE)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((x + 0.05 * y**2, y), dim=-1).expand(B, -1, -1, -1).clone()


FIELDS.update(
    input=_by_strategy(_INPUTS),
    target=_by_strategy(_TARGETS),
    # One scan: the trajectory fit refuses a batch spanning two.
    one_scan_subject_id=lambda c: ["s0"] * B,
    cortex_flatten_grid=_disk_grid,
    unpaired=lambda c: _pairs(8),
    image_ref=lambda c: _flow(20)[:, :, :, 0],
    subject_index=lambda c: torch.arange(B),
    b0_map=lambda c: _rand(B, 1, SIZE, SIZE, seed=12) * 40 - 20,
    **{
        SLICE_PROFILE_RATIO_KEY: lambda c: [4] * B,
        SLICE_PROFILE_Z_AXIS_KEY: lambda c: [3] * B,
    },
)
