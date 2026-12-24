"""Shared base for cold-diffusion processes that degrade by truncating an off-grid trajectory.

A subclass supplies an ordered trajectory, its density weights and a per-rung prefix budget;
rung ``t`` keeps the first ``units_per_rung[t]`` units of that trajectory (spokes, interleaves
or samples), so every rung's sample set is nested in the finer rung's by construction.

The state stays ``[B, C, H, W]`` grid k-space. ``q_sample`` projects onto the trajectory,
keeps the prefix and returns the least-squares estimate of those samples (CG on the NUFFT
normal equations, the shared solve of ``nufft_data_consistency``); ``cascade_batch_masks``
hands the reverse loop the grid bins the prefix informs, so the reveals follow the
trajectory rather than the parent's Cartesian cascade.

``torchkbnufft`` owns the off-grid transform: the documented exemption to non-negotiable 2,
since ``fft2c``/``ifft2c`` have no meaning for samples off the grid. Every on-grid hop here
still goes through them.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.nufft_data_consistency import sample_projection
from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess
from spectramr.models.diffusion.offgrid_build_cache import load_or_build
from spectramr.models.diffusion.offgrid_ladder_reports import OffGridLadderReportsMixin
from spectramr.models.diffusion.offgrid_prefix_constants import (
    COVERAGE_NYQUIST,
    COVERAGE_ON_SAMPLE,
    DEFAULT_LEAST_SQUARES_ITERATIONS,
    inert_rungs,
)
from spectramr.models.diffusion.sample_measurement import SampleMeasurement

__all__ = ["OffGridPrefixProcess"]


class OffGridPrefixProcess(OffGridLadderReportsMixin, KSpaceUndersamplingProcess):
    """Degrade by keeping a prefix of an ordered off-grid trajectory.

    Subclasses implement ``_build_trajectory`` (``[2, N]`` in ``[-pi, pi]``, row 0 on the
    H axis and row 1 on the W axis, the torchkbnufft order), ``_build_dcf`` (``[N]``, or
    ``[T, N]`` for a per-rung solve; it gets the unscaled trajectory and the masks) and ``_prefix_budget`` (``[T]`` units kept per
    rung), and set ``samples_per_unit``, ``total_units``, ``unit_name`` and ``budget_knob``.
    """

    #: No Cartesian bin is a measurement here, so grid DC is refused (non-negotiable 3).
    supports_grid_data_consistency: bool = False
    #: Validation degrades through ``q_sample`` (``cold_rung.rung_measurement``).
    degrades_off_grid: bool = True
    unit_name: str = "units"
    budget_knob: str = "total_units"

    def __init__(
        self,
        *,
        im_size: tuple[int, int] = (256, 256),
        trajectory_extent: float = 1.0,
        least_squares_iterations: int = DEFAULT_LEAST_SQUARES_ITERATIONS,
        schedule_kwargs: dict | None = None,
        kspace_log_scaled: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(schedule_kwargs=schedule_kwargs, **kwargs)
        self.schedule_kwargs = dict(schedule_kwargs or {})
        # NUFFT resampling does not commute with log1p compression (#2341).
        self.kspace_log_scaled = bool(kspace_log_scaled)
        name = type(self).__name__
        declared = self.schedule_kwargs.get("acceleration_range")
        if not declared:
            raise ValueError(
                f"{name} needs an explicit undersampling.acceleration_range: the prefix "
                "budget is the trajectory length / R at each rung, and the fallback "
                "schedule reports an R the arm did not declare (#2114)."
            )
        self.acceleration_range = [float(r) for r in declared]
        if len(self.acceleration_range) != self.num_timesteps:
            raise ValueError(
                f"acceleration_range has {len(self.acceleration_range)} rungs but "
                f"num_timesteps is {self.num_timesteps}; one rung per timestep."
            )
        if getattr(self, "enable_dynamic_mask", False):
            raise ValueError(
                "enable_dynamic_mask randomises the Cartesian mask per sample; a trajectory "
                "prefix IS the acquisition and has no per-sample randomisation. Set it "
                "false on a non-Cartesian arm."
            )
        self.trajectory_extent = float(trajectory_extent)
        if not 0.0 < self.trajectory_extent <= 1.0:
            raise ValueError(f"trajectory_extent must lie in (0, 1], got {trajectory_extent!r}.")
        if self.trajectory_extent < 1.0 and self.phase_encode_axis not in (-1, -2):
            raise ValueError(
                "trajectory_extent < 1 scales the phase-encode axis, and this arm declares "
                f"phase_encode_axis={self.phase_encode_axis!r}; set "
                "data.acquisition.phase_encode_axis to -1 or -2."
            )
        self.im_size = (int(im_size[0]), int(im_size[1]))
        n_cg = least_squares_iterations
        if isinstance(n_cg, bool) or not isinstance(n_cg, int) or n_cg < 1:
            raise ValueError(f"least_squares_iterations must be an integer >= 1, got {n_cg!r}.")
        self.least_squares_iterations = int(least_squares_iterations)

        from spectramr.infrastructure.physics.nufft_ops import NUFFTForwardModel

        raw = self._build_trajectory()
        traj = raw.clone()
        if self.trajectory_extent < 1.0:
            # A linear coordinate scaling; the least-squares x_t does not depend on the DCF scale.
            traj[0 if self.phase_encode_axis == -2 else 1] *= self.trajectory_extent
        self.register_buffer("trajectory", traj, persistent=False)
        self.nufft = NUFFTForwardModel(im_size=self.im_size)

        units = self._prefix_budget()
        inert = inert_rungs(units.tolist())
        if inert:
            collided = sorted({int(units[t]) for t in inert})
            needed = math.ceil(max(self.acceleration_range) * len(self.acceleration_range))
            raise ValueError(
                f"{self.budget_knob}={self.total_units} makes the ladder inert: "
                f"{self.unit_name} budgets {units.tolist()} repeat at {collided}, so those "
                f"rungs emit the same mask. Raise {self.budget_knob} (roughly {needed} or "
                "more) or shorten the acceleration_range."
            )
        # Resolved at construction so the training step runs no calibration NUFFT (rule 9).
        self.register_buffer("units_per_rung", units, persistent=False)
        self.register_buffer("sample_masks", self._build_sample_masks(units), persistent=False)
        built = load_or_build(self, raw, units)
        # A [N] density is shared by every rung; a [T, N] one was solved per rung.
        self.register_buffer("dcf", built["dcf"].expand_as(self.sample_masks), persistent=False)
        self.register_buffer("grid_coverage", built["grid_coverage"].float(), persistent=False)
        identity = torch.tensor(self.acceleration_range) <= 1.0
        self.register_buffer("identity_rung", identity, persistent=False)
        self._last_sample_measurement: SampleMeasurement | None = None

    def _dcf_identity(self) -> dict | None:
        """The density-compensation settings; a subclass returns them to enable the cache."""
        return None

    def _build_trajectory(self) -> Tensor:
        raise NotImplementedError

    def _build_dcf(self, traj: Tensor, sample_masks: Tensor) -> Tensor:
        raise NotImplementedError

    def _prefix_budget(self) -> Tensor:
        raise NotImplementedError

    def _build_sample_masks(self, units: Tensor) -> Tensor:
        """``[T, N]`` prefix masks; a prefix is nested in every longer one."""
        kept = (units * self.samples_per_unit).clamp(max=self.trajectory.shape[-1])
        return (torch.arange(self.trajectory.shape[-1]).view(1, -1) < kept.view(-1, 1)).float()

    def _build_grid_coverage(self) -> Tensor:
        """``[T, H, W]``: the grid bins each rung's prefix determines (interpolated, never measured).

        A bin is covered when a retained sample lies within ``COVERAGE_ON_SAMPLE`` cells of
        its centre, or when each of its four quadrants holds a retained sample within
        ``COVERAGE_NYQUIST`` cells (locally Nyquist-dense). Nearest-bin rounding counted bins
        between spiral turns, which no sample pins, and left 10-15% covered-bin error.
        Row 0 indexes H and row 1 indexes W, as torchkbnufft grids them. Nested because each
        bin's first covering sample index is fixed and the rungs are prefixes.
        """
        height, width = self.im_size
        n = self.trajectory.shape[-1]
        size = torch.tensor([height, width], dtype=torch.float64).view(2, 1)
        pos = (self.trajectory.double() / (2.0 * torch.pi) + 0.5) * size
        base = pos.round().long()
        index = torch.arange(n)
        # First sample index that covers each bin on-sample, and per quadrant (q in 0..3).
        on_sample = torch.full((height * width,), n, dtype=torch.long)
        quadrant = torch.full((4, height * width), n, dtype=torch.long)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                by, bx = base[0] + dy, base[1] + dx
                inside = (by >= 0) & (by < height) & (bx >= 0) & (bx < width)
                ry, rx = pos[0] - by, pos[1] - bx
                dist = torch.sqrt(ry * ry + rx * rx)
                flat = by * width + bx
                near = inside & (dist <= COVERAGE_ON_SAMPLE)
                on_sample.scatter_reduce_(0, flat[near], index[near], reduce="amin")
                dense = inside & (dist <= COVERAGE_NYQUIST)
                q = (ry >= 0).long() * 2 + (rx >= 0).long()
                quadrant.view(-1).scatter_reduce_(
                    0, (q * height * width + flat)[dense], index[dense], reduce="amin"
                )
        first = torch.minimum(on_sample, quadrant.amax(dim=0))
        kept = self.sample_masks.sum(dim=1).round().long().view(-1, 1)
        return (first.view(1, -1) < kept).float().reshape(-1, height, width)

    def cascade_batch_masks(
        self,
        timesteps: Tensor,
        image_shape: tuple[int, int],
        device: torch.device,
        acquired: Tensor | None = None,
    ) -> Tensor:
        """``[B, 1, H, W]``: the grid coverage of each sample's rung, the reverse loop's reveals.

        ``acquired`` is accepted for the parent's contract and not read: an off-grid prefix
        has no per-line budget to count R over.
        """
        del acquired
        if tuple(int(s) for s in image_shape) != self.im_size:
            raise ValueError(
                f"image_shape {tuple(image_shape)} does not match the trajectory's "
                f"{self.im_size}; rebuild the process."
            )
        buf = self.grid_coverage
        rung = timesteps.to(buf.device).long().clamp(0, buf.shape[0] - 1)
        return buf[rung].unsqueeze(1).to(device)


    def q_sample(
        self, x_start: Tensor, t: Tensor, noise: Tensor | None = None, step: int | None = None
    ) -> tuple[Tensor, Tensor]:
        """Degrade by trajectory truncation; returns ``(x_t, coverage [B, 1, H, W])``.

        ``x_t`` is the least-squares estimate of the rung's retained samples:
        ``least_squares_iterations`` CG steps on the density-weighted NUFFT normal equations
        from zero. The DCF is the preconditioner; no gain is applied, since the solve, not a
        scalar, sets the scale.
        ``noise`` and ``step`` are unused: the degradation is deterministic. An R=1 rung returns
        ``x_start`` itself, so the identity rung is exact rather than one solve.
        """
        if x_start.dim() != 4:
            raise ValueError(
                f"{type(self).__name__} expects [B, C, H, W] k-space, got shape "
                f"{tuple(x_start.shape)}."
            )
        height, width = x_start.shape[-2:]
        if (height, width) != self.im_size:
            raise ValueError(
                f"x_start is {height}x{width} but the trajectory was built for "
                f"{self.im_size[0]}x{self.im_size[1]}; rebuild the process."
            )
        device = x_start.device
        traj = self.trajectory.to(device)
        rung = t.to(self.sample_masks.device).long().clamp(0, self.sample_masks.shape[0] - 1)
        masks = self.sample_masks[rung].to(device)

        linear = (
            decompress_kspace_log(x_start, channel_dim=1) if self.kspace_log_scaled else x_start
        )
        # No graph: x_t and the measurement are data, and k NUFFT pairs on B x C x H x W would
        # otherwise hold their activations for a backward that never reads them.
        with torch.no_grad():
            y_full = self.nufft.forward_project(ifft2c(linear), traj)
            # Every row and coil in one batched solve, a fixed step count (no host sync).
            estimate = sample_projection(
                None,
                y_full,
                self.dcf[rung].to(device) * masks,
                self.nufft,
                traj,
                iterations=self.least_squares_iterations,
            )
        self._last_sample_measurement = SampleMeasurement(
            samples=y_full, mask=masks, trajectory=traj, projector=self.nufft
        )
        # ifft2c read real-stacked input as C // 2 complex coils; hand back the caller's layout.
        x_t = fft2c(estimate)
        if not torch.is_complex(x_start):
            x_t = as_interleaved(x_t)
        if self.kspace_log_scaled:
            x_t = compress_kspace_log(x_t, channel_dim=1)
        identity = self.identity_rung[rung].to(device).view(-1, 1, 1, 1)
        x_t = torch.where(identity, x_start, x_t)
        coverage = self.grid_coverage[rung].unsqueeze(1).to(device)
        return x_t, coverage

    def measurement_estimate_record(self) -> dict:
        """How ``x_t`` is formed from the samples, stamped in provenance (non-negotiable 8)."""
        return {"method": "least_squares_cg", "iterations": self.least_squares_iterations}

    @property
    def last_sample_measurement(self) -> SampleMeasurement | None:
        """The measurement the most recent :meth:`q_sample` produced (one NUFFT, not two)."""
        return self._last_sample_measurement
