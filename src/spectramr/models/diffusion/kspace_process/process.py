"""The k-space undersampling forward process."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from spectramr.models.diffusion.kspace_process import (
    ladder_acquired,
    ladder_declared,
    process_budget,
    process_forward,
    process_reports,
)
from spectramr.models.diffusion.kspace_process.accelerator_kwargs import build_accelerator_kwargs
from spectramr.models.diffusion.kspace_process.reverse_noise import validate_forward_noise

if TYPE_CHECKING:
    from torch import Tensor


class KSpaceUndersamplingProcess(nn.Module):
    """Deterministic undersampling process for k-space cold diffusion.

    Delegates to KSpaceMaskGenerator to ensure SSOT for sampling patterns.
    Guarantees Nested Property: M_{t+1} subset of M_t.
    """

    def __init__(
        self,
        num_timesteps: int,
        max_acceleration: float = 8.0,
        base_acceleration: float = 1.0,
        center_fraction: float = 0.0325,
        min_center_fraction: float | None = None,
        mask_type: str = "variable_density",
        seed: int | None = 42,
        schedule_type: str = "linear",
        schedule_kwargs: dict | None = None,
        enable_dynamic_mask: bool = False,
        train_identity_rung: bool = False,
        enforce_nested: bool = False,
        nested_tolerance: float = 0.5,
        mask_direction: str | None = None,
        phase_encode_axis: int | None = None,
        device: torch.device | str | None = None,
        forward_noise_sigma: float = 0.0,
        forward_noise_schedule: str = "linear_t",
    ) -> None:
        """Initialize k-space undersampling process.

        Args:
            num_timesteps: Number of diffusion timesteps.
            max_acceleration: Maximum acceleration factor, reached at t=T-1.
            base_acceleration: Minimum acceleration factor, at t=0.
            center_fraction: ACS fraction at low acceleration (R≈1).
            min_center_fraction: ACS fraction at max acceleration.
                If None, uses center_fraction (static behavior).
            mask_type: Sampling pattern type.
            seed: Random seed for reproducibility.
            schedule_type: Acceleration schedule type.
            schedule_kwargs: Additional schedule parameters.
            enforce_nested: Coerce the cascade so ``M_{t+1}`` is a subset of
                ``M_t`` at every timestep, which is what cold diffusion's
                forward process assumes. Applies to the fixed-seed cascade only;
                see ``enable_dynamic_mask`` below, which deliberately varies the
                pattern per sample and is left unenforced.
            nested_tolerance: Minimum share of the family's OWN raw draw at each
                timestep that the enforced mask must retain before construction
                raises. The denominator is the raw draw rather than the
                continuous ``1 / declared_R`` -- line quantisation means the two
                can never coincide, which used to make ``1.0`` unsatisfiable for
                every family. Declared-R drift is :meth:`declared_ladder_defects`.
            mask_direction: ``phase`` or ``readout``; mapped onto the
                accelerator's ``line_axis`` through ``phase_encode_axis``.
            phase_encode_axis: ``data.acquisition.phase_encode_axis`` (-1 or
                -2). Required by a ``phase``/``readout`` direction; there is
                no default (#2160).
            enable_dynamic_mask: When True, ``q_sample`` draws a fresh
                accelerator seed *per sample* (during training only), so the
                model sees many distinct undersampling PATTERNS per acceleration
                level instead of one fixed pattern. The acceleration FRACTION is
                unchanged — only which lines are kept varies. ``False`` (default)
                keeps the single seeded pattern, preserving legacy behaviour and
                reproducible validation. Wires the previously-dead
                ``acceleration.enable_dynamic_mask`` config knob (pitfall #15).
            train_identity_rung: When True, :meth:`min_meaningful_timestep`
                returns 0 even at ``R(0) == 1``, so the fully-sampled rung is
                trained instead of excluded. No effect when ``R(0) > 1`` — the
                floor is already 0 there. See that method for why the default
                excludes it and when overriding is correct.
            device: Device the mask generator serves masks from, inherited from
                the run configuration by ``resolve_generator_kwargs`` (step 3d).
                Gates the device-resident mask table: left ``None`` the
                generator is CPU-pinned and every ``q_sample`` pays a host sync
                (#1508). Not resolved here -- pass an already-resolved device
                (non-negotiable 9b); ``None`` means "CPU, as before".
        """
        super().__init__()
        self.num_timesteps = num_timesteps
        # Training-time noise on the unmeasured bins of x_t (see ``q_sample``); 0 is off.
        self.forward_noise_sigma, self.forward_noise_schedule = validate_forward_noise(
            forward_noise_sigma, forward_noise_schedule
        )
        self.max_accel = max_acceleration
        self.base_acceleration = base_acceleration
        self.center_fraction = center_fraction
        self.min_center_fraction = (
            min_center_fraction if min_center_fraction is not None else center_fraction
        )
        self.mask_type = mask_type
        self.seed = seed
        self.enable_dynamic_mask = enable_dynamic_mask
        self.train_identity_rung = train_identity_rung
        self.enforce_nested = enforce_nested
        self.nested_tolerance = nested_tolerance
        self.mask_direction = mask_direction
        self.phase_encode_axis = phase_encode_axis
        # First-batch line-axis verdict per split, read by the snapshot
        # provenance; see ``check_line_axis``.
        self.line_axis_gate: dict[str, dict[str, Any]] = {}
        # Plane shape -> the fixed line ranking the acquired-line budget reads, and
        # the (core, core size, top-rung kept lines) every batch's budget is checked against.
        self._line_rankings: dict[tuple[int, int], Any] = {}
        self._budget_cores: dict[tuple[int, int], tuple[Tensor, int, int]] = {}
        self._core_planes: dict[tuple[int, int, str], Tensor] = {}
        # (H, W, device) -> the core reading the coil-map calibration admission decides on.
        self.calibration_readings: dict[tuple[int, int, str], tuple[Any, Tensor]] = {}
        self._budget_core_devices: dict[tuple[tuple[int, int], str], Tensor] = {}
        self._ranking_devices: dict[tuple[tuple[int, int], str], Any] = {}
        # Dynamic draws keyed without a caller step count calls instead (see q_sample).
        self._dynamic_calls = 0

        # Use SSOT Mask Generator
        # We pass max_acceleration and base_acceleration into the generator's
        # default config so the accelerator uses the correct range [base, max].
        # ``min_center_fraction`` was stored on this process and never forwarded,
        # so the accelerator fell back to a STATIC ``center_fraction``. A static
        # 8% ACS is the entire sampling budget at R=12.5, so every nominally-
        # higher rung realised the same ~8%-of-k-space mask: the exp_11 ladder
        # declared [2,4,8,10,12,16,32] and topped out at an effective 12.2x,
        # with R=16 and R=32 identical (issue #534). The mapping now lives in
        # ``build_accelerator_kwargs`` so the strategy-side and builder-side
        # generators cannot drift away from it again.
        # The mask device is INHERITED from the run configuration, never sniffed
        # from a tensor at call time. ``KSpaceMaskGenerator`` serves masks from a
        # device-resident ``[T, 1, H, W]`` table only when BOTH its own device and
        # the incoming ``timesteps`` are non-CPU; constructed device-less this
        # process pinned the generator to CPU, so every ``q_sample`` on the
        # training path fell back to the ``timesteps.to("cpu").tolist()`` host
        # sync the table exists to remove (#1508). ``None`` keeps the historical
        # CPU behaviour -- resolution is the caller's job (non-negotiable 9b), and
        # resolving here would raise on every legitimately CPU-only construction
        # (the witness schedule check, unit tests, CI wiring).
        self.mask_device = None if device is None else torch.device(device)
        # Imported here: infrastructure.training pulls the model builders, which re-enter this package.
        from spectramr.infrastructure.training.utils.kspace_masks import (
            create_kspace_mask_generator,
        )

        self.mask_generator = create_kspace_mask_generator(
            num_timesteps=num_timesteps,
            default_pattern=mask_type,
            device=self.mask_device,
            accelerator_kwargs=build_accelerator_kwargs(
                max_acceleration=max_acceleration,
                base_acceleration=base_acceleration,
                center_fraction=center_fraction,
                min_center_fraction=min_center_fraction,
                seed=seed,
                schedule_type=schedule_type,
                schedule_kwargs=schedule_kwargs,
                enforce_nested=enforce_nested,
                nested_tolerance=nested_tolerance,
                mask_direction=mask_direction,
                phase_encode_axis=phase_encode_axis,
            ),
        )

    min_meaningful_timestep = ladder_declared.min_meaningful_timestep

    describe_ladder = ladder_declared.describe_ladder

    declared_ladder_defects = ladder_declared.declared_ladder_defects

    _acquired_ladder_defects = ladder_acquired._acquired_ladder_defects

    ladder_over_acquired = ladder_acquired.ladder_over_acquired

    assert_ladder_realisable = ladder_declared.assert_ladder_realisable

    mask_at = ladder_acquired.mask_at

    @property
    def line_axis(self) -> str | None:
        """The built accelerator's ``line_axis`` (``y`` rows, ``x`` columns), or None.

        Read off the family that was constructed rather than re-derived from
        ``mask_direction``, so a family's own default is reported too. None for
        a 2-D point pattern.
        """
        accelerator = self.mask_generator._get_accelerator(self.mask_type)
        return getattr(getattr(accelerator, "accelerator", accelerator), "line_axis", None)

    @property
    def line_dim(self) -> int | None:
        """The plane dimension the mask's lines index (-2 rows, -1 columns), or None."""
        axis = self.line_axis
        return None if axis is None else (-2 if axis == "y" else -1)

    guaranteed_core_plane = process_budget.guaranteed_core_plane

    acquired_lines = process_budget.acquired_lines

    budgets_bins = property(process_budget.budgets_bins)

    trajectory_family = property(process_budget.trajectory_family)

    acquired_support = process_budget.acquired_support

    _budgeted = process_budget._budgeted

    _budget_strict = process_budget._budget_strict

    _line_ranking = process_budget._line_ranking

    _points_core = process_budget._points_core

    _budget_core = process_budget._budget_core

    _budget_core_on = process_budget._budget_core_on

    _ranking_on = process_budget._ranking_on

    check_core_budget = process_budget.check_core_budget

    realised_r_over_acquired = ladder_acquired.realised_r_over_acquired

    _check_core_fits = process_budget._check_core_fits

    def forward_noise_record(self) -> dict[str, Any]:
        """The declared training-time noise, stamped beside ``mask_scope`` in provenance."""
        return {"sigma": self.forward_noise_sigma, "schedule": self.forward_noise_schedule}

    mask_scope = process_reports.mask_scope

    check_line_axis = process_reports.check_line_axis

    _cascade_masks = process_reports._cascade_masks

    nesting_leak_report = process_reports.nesting_leak_report

    inert_step_report = process_reports.inert_step_report

    removed_line_energy_stats = process_reports.removed_line_energy_stats

    schedule_certification_report = process_reports.schedule_certification_report

    q_sample = process_forward.q_sample

    cascade_batch_masks = process_forward.cascade_batch_masks

    _dynamic_seeds = process_forward._dynamic_seeds

    _generate_batch_masks_dynamic = process_forward._generate_batch_masks_dynamic

    _budget_dynamic_draws = process_forward._budget_dynamic_draws

    _dynamic_draws_torch = process_forward._dynamic_draws_torch
