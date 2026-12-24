"""``dc_method: nufft_sample`` -- sample-domain projection for an off-grid cold-diffusion process.

The process keeps its state as grid k-space; what it measured is trajectory samples. Each
call takes the prediction to the image (``ifft2c``), closes the residual at the rung's
retained samples with :func:`~spectramr.infrastructure.physics.nufft_data_consistency.sample_projection`
(the one owner of the sample-domain math) and returns to k-space (``fft2c``).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.nufft_data_consistency import (
    DEFAULT_CG_ITERATIONS,
    align_sample_mask,
    sample_projection,
)

__all__ = ["NUFFTSampleDataConsistency", "rung_of_sample_mask"]


def rung_of_sample_mask(sample_mask: Tensor, sample_masks: Tensor) -> Tensor:
    """``[B]`` rung of a prefix mask ``[B, N]``: its length, distinct per rung by construction."""
    kept = sample_mask.sum(dim=-1, keepdim=True)
    counts = sample_masks.to(sample_mask.device).sum(dim=-1).unsqueeze(0)
    return (kept - counts).abs().argmin(dim=-1)


class NUFFTSampleDataConsistency(nn.Module):
    """``project`` on a cold-diffusion off-grid process whose state is grid k-space.

    Reads the process's trajectory, density weights, prefix masks, NUFFT and log1p state,
    and per call the measurement its latest ``q_sample`` published. The process is held
    outside the module tree (no state-dict keys); a deep copy copies it with its generator.
    ``blend`` is ``dc_weight`` in ``(0, 1]``.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    def __init__(
        self, process: Any, *, blend: float = 1.0, iterations: int = DEFAULT_CG_ITERATIONS
    ) -> None:
        super().__init__()
        if not getattr(process, "degrades_off_grid", False):
            raise ValueError(
                f"dc_method='nufft_sample' enforces trajectory samples, and "
                f"{type(process).__name__} degrades on the grid; declare a grid method."
            )
        if not 0.0 < float(blend) <= 1.0:
            raise ValueError(
                f"dc_method='nufft_sample' reads dc_weight as a blend in (0, 1], got {blend!r}."
            )
        if int(iterations) < 1:
            raise ValueError(f"iterations must be >= 1, got {iterations!r}.")
        self.__dict__["_process"] = process
        self.blend = float(blend)
        self.iterations = int(iterations)
        self.log_scaled = bool(process.kspace_log_scaled)

    def forward(
        self, x: Tensor, measured_kspace: Tensor, mask: Tensor, acs_mask=None, is_kspace_domain=True
    ) -> Tensor:
        """``x`` with the retained samples enforced, in its own layout.

        ``measured_kspace`` and ``mask`` (gridded rung, coverage) are the grid-layer
        contract; neither is a measurement here, so neither is read.
        """
        del measured_kspace, mask, acs_mask
        if not is_kspace_domain:
            raise ValueError("NUFFTSampleDataConsistency acts on k-space predictions only.")
        process = self._process
        measurement = process.last_sample_measurement
        if measurement is None:
            raise ValueError(
                "dc_method='nufft_sample' was called before the forward process published a "
                "sample measurement; degrade the batch through process.q_sample first."
            )
        if measurement.samples.shape[0] != x.shape[0]:
            raise ValueError(
                f"the published sample measurement holds {measurement.samples.shape[0]} rows "
                f"and the prediction {x.shape[0]}: it belongs to another batch."
            )
        device = x.device
        image = ifft2c(decompress_kspace_log(x, channel_dim=1) if self.log_scaled else x)
        samples = measurement.samples.to(device=device, dtype=image.dtype)
        if samples.shape[1] != image.shape[1]:
            raise ValueError(
                f"the measurement has {samples.shape[1]} coils and the prediction {image.shape[1]}."
            )
        sample_mask = align_sample_mask(measurement.mask, x.shape[0], samples.shape[-1]).to(device)[
            :, 0
        ]
        weights = (
            process.dcf.to(device)[rung_of_sample_mask(sample_mask, process.sample_masks)]
            * sample_mask
        )
        out = fft2c(
            sample_projection(
                image,
                samples,
                weights,
                process.nufft,
                process.trajectory.to(device),
                iterations=self.iterations,
                blend=self.blend,
            )
        )
        if not torch.is_complex(x):
            out = as_interleaved(out)
        if self.log_scaled:
            out = compress_kspace_log(out, channel_dim=1)
        return out.to(x.dtype)

    def extra_repr(self) -> str:
        return f"blend={self.blend}, iterations={self.iterations}, log_scaled={self.log_scaled}"
