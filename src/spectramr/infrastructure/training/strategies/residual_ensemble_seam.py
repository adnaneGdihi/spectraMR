"""Stage A residual seam: one sampler call for ``mu``, then N members ``mu + r_i`` (spec §5).

The draw, gate, support and providers are A2's (``models/diffusion/null_space_residual.py``,
``residual_scales.py``), the kappa table A3's artifact. This module owns only what joins them to
the validation batch: the calibration key a pass needs, the per-row contrast and subject names,
the measurement-noise factor the energy score adds, and the per-batch draw.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from spectramr.config.schemas.residual_sampling import residual_mode
from spectramr.core.metrics.acquired_bin_error import acquirable_bins
from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.ring_power import RING_PARTITION
from spectramr.data.batch_types import read_batch_field

# A module binding, read at call time: residual_calibration imports models.diffusion, whose
# kspace_process imports this package, so a name import fails when that module loads first.
from spectramr.infrastructure.calibration import residual_calibration as artifact_io
from spectramr.infrastructure.physics.whitened_guard_dc import committed_unit_cholesky
from spectramr.models.diffusion.null_space_residual import (
    check_residual_support,
    draw_null_space_residual,
    free_bins,
    ring_gap_cells,
    ring_snr_gate,
)
from spectramr.models.diffusion.residual_scales import resolve_residual_scale

#: Seed offset of the energy score's measurement-noise stream: far above any member offset
#: (``ensemble_samples`` <= 4), so it never shares a stream with a member.
NOISE_STREAM_OFFSET = 1 << 20
#: Offsets one (batch, rung, rank) block spans: above the noise stream, so blocks never overlap.
#: Block 0 starts one stride up: offsets below it belong to the sampler and its C6 members.
STREAM_STRIDE = 1 << 21


def stream_block(batch_index: int, rung: int, rungs: int, rank: int, world_size: int) -> int:
    """The base offset of one draw: distinct per (batch, rung, rank), fixed run to run."""
    values = (batch_index, rung, rungs, rank, world_size)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in values):
        raise TypeError(f"stream_block takes ints, got {values!r}.")
    if batch_index < 0 or not 0 <= rung < rungs or not 0 <= rank < world_size:
        raise ValueError(
            f"stream_block: batch {batch_index}, rung {rung}/{rungs}, rank {rank}/{world_size}."
        )
    return STREAM_STRIDE * ((batch_index * rungs + rung) * world_size + rank + 1)


def row_names(batch_data: Any, field: str, flat_batch: int) -> list[str]:
    """One string per row the generator sees, read off the batch and expanded volume-major."""
    values = read_batch_field(batch_data, field)
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list | tuple) or not values:
        raise ValueError(f"the residual seam needs the batch's {field!r} names; it carries none.")
    if flat_batch % len(values):
        raise ValueError(f"{len(values)} {field!r} names cannot be spread over {flat_batch} rows.")
    per = flat_batch // len(values)
    return [str(v) for v in values for _ in range(per)]


def calibration_key_for(
    config: Any,
    checkpoint: str | Path,
    *,
    horizon: int,
    mask_family: str,
    num_coils: int,
    matrix_size: tuple[int, int],
    accelerations: Sequence[float],
) -> artifact_io.CalibrationKey:
    """The one builder of the key a calibration is fitted under and loaded against."""
    residual = config.validation.sampling.residual
    contrasts = config.data.pairing.contrasts
    if not contrasts:
        raise ValueError(
            "a residual calibration is keyed by contrast name: declare data.pairing.contrasts "
            "(e.g. [T1, T2]; FLAIR has two repetitions and cannot be calibrated)."
        )
    return artifact_io.CalibrationKey(
        checkpoint_sha256=artifact_io.checkpoint_sha256(checkpoint),
        horizon=int(horizon),
        contrasts=tuple(contrasts),
        accelerations=tuple(float(a) for a in accelerations),
        gap_edges=tuple(residual.gap_edges),
        num_coils=int(num_coils),
        coil_basis="whitened" if config.data.coils.whitening.enabled else "raw",
        gate_tau=float(residual.gate_tau),
        mask_family=str(mask_family),
        matrix_size=(int(matrix_size[0]), int(matrix_size[1])),
    )


def artifact_path(config: Any, checkpoint: str | Path | None) -> Path:
    """``validation.sampling.residual.calibration``, with ``auto`` beside the checkpoint."""
    declared = config.validation.sampling.residual.calibration
    if declared != "auto":
        return Path(declared)
    if checkpoint is None:
        raise ValueError(
            "validation.sampling.residual.calibration: auto names the artifact beside the "
            "checkpoint a validate-only pass resumes from, and this run resumed from none."
        )
    return artifact_io.calibration_path(checkpoint)


def noise_factor(source: str, sigma: Tensor, num_coils: int) -> Tensor:
    """``[B, C, C]`` one repetition's noise in the model basis: ``sigma_s L``.

    ``L`` is the committed unit Cholesky factor under ``committed`` and ``I`` under ``whitened``.
    """
    if source == "committed":
        unit = committed_unit_cholesky().to(torch.complex64)
        if unit.shape[-1] != num_coils:
            raise ValueError(f"the committed factor has {unit.shape[-1]} coils, data {num_coils}.")
    elif source == "whitened":
        unit = torch.eye(num_coils, dtype=torch.complex64)
    else:
        raise ValueError(f"noise_sigma_source={source!r} supplies no residual noise factor.")
    sigma = sigma.reshape(-1).to(torch.float32)
    return sigma[:, None, None].to(unit.device) * unit[None]


@dataclass(frozen=True)
class ResidualRung:
    """One batch's draw, in the generator's output layout and model basis."""

    #: ``[N, B, C, H, W]`` members ``mu + r_i`` (``C`` interleaved when ``mu`` is real).
    members: Tensor
    #: ``[B, 1, H, W]`` bool: the bins a residual may occupy.
    free: Tensor
    #: ``[B, 1, H, W]`` bool: ``free`` before kappa, i.e. what the data alone opened.
    gate_free: Tensor
    #: ``[B, 1, H, W]`` analytic object k-space std ``sigma_s sqrt(kappa) G Pi``.
    std: Tensor
    #: ``[B, len(RING_PARTITION)]`` bool SNR gate.
    gate_open: Tensor
    #: ``[B, C, C]`` measurement-noise factor in the model basis.
    noise_factor: Tensor
    #: The energy score's dedicated noise stream; never a member stream.
    noise_generator: torch.Generator


class ResidualEnsembleSeam:
    """The provider and kappa table of one validate-only pass, and its per-batch draw."""

    def __init__(
        self, config: Any, checkpoint: str | Path | None, key: artifact_io.CalibrationKey
    ) -> None:
        self.mode = residual_mode(config.validation.sampling)
        if self.mode == "none":
            raise ValueError("the residual seam is built only under a residual mode.")
        self.path = artifact_path(config, checkpoint)
        self.calibration = artifact_io.load_residual_calibration(self.path, key)
        self.key = key
        self.artifact_sha256 = artifact_io.checkpoint_sha256(self.path)
        # The delivered kappa, never kappa_joint (A3: the joint estimate is a diagnostic).
        self.provider = resolve_residual_scale(
            self.mode, kappa=self.calibration.kappa, gap_edges=key.gap_edges
        )

    def provenance(self) -> dict[str, Any]:
        """What ``ensemble_provenance["residual"]`` stamps."""
        return {
            "mode": self.mode,
            "calibration": str(self.path),
            "artifact_sha256": self.artifact_sha256,
            "checkpoint_sha256": self.key.checkpoint_sha256,
            "gate_tau": self.key.gate_tau,
            "gap_edges": list(self.key.gap_edges),
            "accelerations": list(self.key.accelerations),
            "contrasts": list(self.key.contrasts),
            "stream_offset": "STREAM_STRIDE*((batch*rungs + rung)*world_size + rank + 1) + member",
            "stream_stride": STREAM_STRIDE,
        }

    def check_batch(self, num_coils: int, matrix_size: tuple[int, int]) -> None:
        """Raise when a batch's geometry is not the one the artifact was loaded for."""
        if (num_coils, tuple(matrix_size)) != (self.key.num_coils, self.key.matrix_size):
            raise ValueError(
                f"batch coils/matrix {(num_coils, tuple(matrix_size))} differ from the "
                f"calibration's {(self.key.num_coils, self.key.matrix_size)}."
            )

    def draw(
        self,
        mu: Tensor,
        *,
        measurement: Tensor,
        mask: Tensor,
        full_kspace: Tensor,
        smaps: Tensor,
        noise_sigma: Tensor,
        noise_source: str,
        line_dim: int,
        contrast: list[str],
        accel: float,
        seed: int,
        n_members: int,
        batch_index: int,
        rank: int = 0,
        world_size: int = 1,
    ) -> ResidualRung:
        """``n_members`` members around ``mu``; member ``i`` draws on ``member_generator``.

        The offset is ``stream_block(...) + i`` (noise: ``+ NOISE_STREAM_OFFSET``), so two
        batches, rungs or ranks never replay one residual.
        """
        # Lazy: kspace_process imports infrastructure.training, which imports this module.
        from spectramr.models.diffusion.kspace_process import member_generator

        accels = self.key.accelerations
        if float(accel) not in accels:
            raise ValueError(f"rung R={accel} is not one of the calibration's {accels}.")
        block = stream_block(
            int(batch_index), accels.index(float(accel)), len(accels), rank, world_size
        )
        mu_c = _as_complex_image(mu)
        measured = _as_complex_image(measurement)
        mask = (mask.real if torch.is_complex(mask) else mask).amax(dim=1, keepdim=True)
        cells = ring_gap_cells(mask, line_dim, self.key.gap_edges)
        gate = ring_snr_gate(measured, mask, noise_sigma, self.key.gate_tau)
        scale = self.provider.scale(mu_c, cells, contrast, float(accel), noise_sigma)
        acquirable = acquirable_bins(_as_complex_image(full_kspace))
        gate_free = free_bins(mask, acquirable, gate, cells, torch.ones_like(scale))
        free = gate_free & (scale > 0)
        residuals = torch.stack(
            [
                draw_null_space_residual(scale, smaps, free, member_generator(seed, block + i))
                for i in range(int(n_members))
            ]
        )
        # One support check per batch over every member: A2's host-sync bound.
        check_residual_support(residuals.transpose(0, 1).flatten(1, 2), free)
        members = mu_c.unsqueeze(0) + residuals.to(mu_c.dtype)
        if not torch.is_complex(mu):
            members = torch.stack([as_interleaved(m) for m in members]).to(mu.dtype)
        return ResidualRung(
            members=members,
            free=free.unsqueeze(1),
            gate_free=gate_free.unsqueeze(1),
            std=(scale * free).unsqueeze(1),
            gate_open=gate,
            noise_factor=noise_factor(noise_source, noise_sigma, mu_c.shape[1]),
            noise_generator=member_generator(seed, block + NOISE_STREAM_OFFSET),
        )


def gate_open_rings(rung: ResidualRung) -> list[list[str]]:
    """Per sample, the ring names the gate opened (a host read: snapshot use only)."""
    return [
        [name for name, on in zip(RING_PARTITION, row, strict=True) if on]
        for row in rung.gate_open.tolist()
    ]


__all__ = [
    "NOISE_STREAM_OFFSET",
    "STREAM_STRIDE",
    "ResidualEnsembleSeam",
    "ResidualRung",
    "artifact_path",
    "calibration_key_for",
    "gate_open_rings",
    "noise_factor",
    "row_names",
    "stream_block",
]
