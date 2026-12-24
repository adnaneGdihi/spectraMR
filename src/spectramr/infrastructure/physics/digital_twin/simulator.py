"""Digital Twin MRI Simulator — Joint Forward Physics Model.

Embeds mathematically perfect synthetic digital anchor markers into clean
anatomy and applies physically-accurate simulated degradation.

Physics Model:
    Synthetic markers are fixed in simulated FOV coordinates (corners).
    The brain MOVES but the markers DO NOT.

    Therefore:
    1. Motion artifacts → apply to anatomy ONLY (before marker embedding)
    2. Simulated scanner artifacts → apply to the JOINT image:
       - B0 inhomogeneity (geometric distortion + signal dropout)
       - B1 non-uniformity (spatially varying flip angle → intensity bias)
       - K-space undersampling (aliasing wraps across entire FOV)
       - Gibbs ringing (truncation artifacts)
       - Complex AWGN → Rician noise in magnitude
       - Chemical shift (fat-water frequency offset)
       - Eddy currents (gradient-induced linear phase)
       - Spike noise (RF zipper artifacts)
       - RF crosstalk (multi-slice signal bleeding)

Pipeline:
    Clean anatomy → Apply motion (k-space phase ramp) → IFFT
    → Embed synthetic corner markers → FFT joint image
    → Apply B0 phase → Apply undersampling mask → Add k-space noise
    → Apply chemical shift, eddy, spikes → IFFT → Apply B1 bias, crosstalk
    → Corrupted joint image

Marker Types:
    - ``gaussian``: 4 isotropic Gaussians at FOV corners (smooth, sub-pixel)
    - ``cross``:    4 thin crosshair fiducials at corners (sharp, k-space QC)

Motion Models:
    - ``rigid``:       Global translation via k-space phase ramp
    - ``periodic``:    Sinusoidal respiratory/cardiac motion per PE line
    - ``random_shot``: Independent per-line random phase jitter
    - ``elastic``:     Non-rigid deformation via low-frequency displacement field

References:
    * Epperson et al., "Creation of fully sampled MR finger dataset,"
      MRM 2021.
    * Macovski A., "Noise in MRI," MRM 36:494-497, 1996. (k-space noise stats)
    * Bernstein, King & Zhou, *Handbook of MRI Pulse Sequences*, Elsevier
      2004. (B0 distortion, eddy currents, N/2 ghost, Maxwell)
    * Pruessmann et al., "SENSE: sensitivity encoding for fast MRI,"
      MRM 42:952-962, 1999. (multi-coil model)
    * Koolstra et al., "Image distortion correction for MRI in low field
      permanent magnets with strong gradient nonlinearity," MAGMA 34:631,
      2021. (Halbach-informed B0 polynomial model)
    * Lustig, Donoho, Pauly, "Sparse MRI: The application of compressed
      sensing for rapid MR imaging," MRM 58:1182, 2007. (variable-density)
    * Andersson et al., "How to correct susceptibility distortions in
      spin-echo echo-planar images," NeuroImage 20:870, 2003.

The expanded degradation taxonomy with a deterministic ``(theta, seed)``
contract suitable for Sobol / MI / BT meta-evaluation lives in
:mod:`spectramr.infrastructure.physics.degradations`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES, SeverityAxis
from spectramr.core.seeding import rng_scope
from spectramr.infrastructure.physics.degradations.conditions import b0_shift_sequence
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.digital_twin import (
    forward_pass as _forward_pass,
)
from spectramr.infrastructure.physics.digital_twin import (
    realised_levels as _realised_levels,
)
from spectramr.infrastructure.physics.digital_twin import (
    receiver_noise as _receiver_noise,
)
from spectramr.infrastructure.physics.digital_twin import (
    registry_axes as _registry_axes,
)
from spectramr.infrastructure.physics.digital_twin import (
    severity as _severity,
)
from spectramr.infrastructure.physics.digital_twin.call_seed import draw_call_seed
from spectramr.infrastructure.physics.digital_twin.coloured_noise import build_coloured_noise
from spectramr.infrastructure.physics.digital_twin.fiducials import CornerFiducialEmbedder
from spectramr.infrastructure.physics.digital_twin.levels import (
    _MASK_AXIS_REQUIRED,
    TRAINING_CORRUPTION_FACTOR,
    _level,
    _reject_profile_conflicts,
)
from spectramr.infrastructure.physics.digital_twin.motion import (
    _MOTION_SIMULATORS,
)
from spectramr.infrastructure.physics.digital_twin.undersampling import (
    require_realisable_acceleration,
)
from spectramr.infrastructure.physics.digital_twin.voxel_spacing import (
    mm_to_pixels,
    resolve_voxel_spacing,
)
from spectramr.infrastructure.physics.line_axis import LINE_AXIS_DIM, line_axis_for
from spectramr.infrastructure.physics.twin_levels import validate_degradation_knobs

if TYPE_CHECKING:
    from spectramr.infrastructure.physics.scanner_profile import ScannerProfile

logger = logging.getLogger(__name__)


class DigitalTwinSimulator(nn.Module):
    """Joint forward physics model with correct artifact separation.

    Physically correct corruption pipeline:
        1. Motion → anatomy ONLY (brain moves, markers don't)
        2. Embed markers into motion-corrupted anatomy
        3. Scanner artifacts → JOINT image:
           a. B0 inhomogeneity (phase distortion in k-space)
           b. Undersampling (Cartesian line skipping)
           c. Gibbs ringing (k-space truncation)
           d. Complex AWGN (→ Rician noise in magnitude)
           e. Chemical shift (fat-water displacement)
           f. Eddy currents (gradient-induced phase)
           g. Spike noise (RF zipper artefact)
        4. B1 bias field (image-space intensity modulation)
        5. RF crosstalk (multi-slice bleed-through)

    Every level knob defaults to ``DigitalTwinConfig``'s value, so a bare constructor
    and ``from_config(DigitalTwinConfig())`` build the same twin.

    Args:
        im_size: Image dimensions (H, W).
        marker_type: ``"gaussian"`` or ``"cross"``.
        motion_type: ``"rigid"``, ``"periodic"``, ``"random_shot"``,
            or ``"elastic"``.
        noise_covariance: ``white`` or ``committed_m4raw`` (coil-coloured receiver noise).
        snr_range: (min, max) target power SNR in dB (see ``physics.snr``); the default is
            the power equivalent of the former amplitude (10, 25).
        max_translation_mm: Max rigid motion shift in millimetres (pixels = mm / voxel size).
        max_rotation: Max rotation in radians.
        b0_strength: B0 inhomogeneity strength (0-1).
        b1_strength: B1 bias field strength (0-1).
        acceleration: Undersampling acceleration factor (1=fully sampled).
        gibbs_truncation: K-space truncation fraction (1=no Gibbs).
        enable_motion: Enable motion corruption.
        enable_b0: Enable B0 inhomogeneity.
        enable_b1: Enable B1 bias field.
        enable_undersampling: Enable k-space undersampling.
        enable_gibbs: Enable Gibbs ringing.
        enable_chemical_shift: Enable fat-water chemical shift.
        chemical_shift_hz: Fat-water offset in Hz; pixels = Hz x readout length x dwell.
        enable_eddy_current: Enable eddy current artifacts.
        eddy_strength: Eddy current phase strength.
        enable_spike_noise: Enable RF spike noise.
        spike_probability: Per-element spike probability.
        enable_rf_crosstalk: Enable multi-slice RF crosstalk.
        crosstalk_fraction: Crosstalk signal fraction.
    """

    def __init__(
        self,
        im_size: tuple[int, int] = (256, 256),
        marker_type: str = _level("marker_type"),
        motion_type: str = _level("motion_type"),
        motion_composite: list[str] | None = None,
        motion_severity: float = _level("motion_severity"),
        snr_range: tuple[float, float] = (_level("snr_min"), _level("snr_max")),
        max_translation_mm: float = _level("max_translation_mm"),
        max_rotation: float = _level("max_rotation"),
        motion_amplitude_mm: float = _level("motion_amplitude_mm"),
        motion_frequency: float = _level("motion_frequency"),
        elastic_modes: int = _level("elastic_modes"),
        b0_strength: float = _level("b0_strength"),
        b1_strength: float = _level("b1_strength"),
        acceleration: float = _level("acceleration"),
        gibbs_truncation: float = _level("gibbs_truncation"),
        enable_motion: bool = _level("enable_motion"),
        enable_b0: bool = _level("enable_b0"),
        enable_b1: bool = _level("enable_b1"),
        enable_undersampling: bool = _level("enable_undersampling"),
        enable_gibbs: bool = _level("enable_gibbs"),
        enable_chemical_shift: bool = _level("enable_chemical_shift"),
        chemical_shift_hz: float = _level("chemical_shift_hz"),
        enable_eddy_current: bool = _level("enable_eddy_current"),
        eddy_strength: float = _level("eddy_strength"),
        enable_spike_noise: bool = _level("enable_spike_noise"),
        spike_probability: float = _level("spike_probability"),
        enable_rf_crosstalk: bool = _level("enable_rf_crosstalk"),
        crosstalk_fraction: float = _level("crosstalk_fraction"),
        # ── New corruption modules ──────────────────────
        enable_b0_distortion: bool = _level("enable_b0_distortion"),
        b0_dwell_time: float = _level("b0_dwell_time"),
        enable_gradient_nonlinearity: bool = _level("enable_gradient_nonlinearity"),
        gradient_nonlinearity_severity: float = _level("gradient_nonlinearity_severity"),
        enable_rf_zipper: bool = _level("enable_rf_zipper"),
        rf_zipper_location: float = _level("rf_zipper_location"),
        rf_zipper_intensity: float = _level("rf_zipper_intensity"),
        enable_magic_angle: bool = _level("enable_magic_angle"),
        magic_angle_te: float = _level("magic_angle_te"),
        magic_angle_t2_base: float = _level("magic_angle_t2_base"),
        magic_angle_t2_magic: float = _level("magic_angle_t2_magic"),
        magic_angle_collagen_fraction: float = _level("magic_angle_collagen_fraction"),
        magic_angle_tissue_class: str = "msk",
        progressive_degradations: list[str] | None = None,
        degradation_ranges: dict[str, tuple[float, float]] | None = None,
        degradation_schedule: str = _level("degradation_schedule"),
        degradation_schedules: dict[str, str] | None = None,
        degradation_schedule_power: float = _level("degradation_schedule_power"),
        severity_axes: Mapping[str, SeverityAxis | Mapping[str, Any]] | None = None,
        # ── Opt-in architectural flags ──
        marker_is_water_only: bool = False,
        per_channel_marker_prior: bool = False,
        coherent_3d_motion: bool = False,
        scanner_profile: ScannerProfile | None = None,
        mask_axis: str | None = _level("mask_axis"),
        phase_encode_axis: int | None = None,
        center_fraction: float = _level("center_fraction"),
        voxel_spacing_source: str = _level("voxel_spacing_source"),
        voxel_spacing_mm: tuple[float, float] | None = _level("voxel_spacing_mm"),
        arm_name: str | None = None,
        noise_covariance: str = _level("noise_covariance"),
    ) -> None:
        super().__init__()
        self.noise_covariance = noise_covariance
        self._coloured_noise = build_coloured_noise(noise_covariance)
        # None takes the schema's container default, a fresh copy per twin.
        if motion_composite is None:
            motion_composite = _level("motion_composite")
        if progressive_degradations is None:
            progressive_degradations = _level("progressive_degradations")
        if degradation_ranges is None:
            degradation_ranges = _level("degradation_ranges")
        if degradation_schedules is None:
            degradation_schedules = _level("degradation_schedules")
        if severity_axes is None:
            severity_axes = _level("severity_axes")
        self.im_size = im_size
        self.marker_type = marker_type
        self.motion_type = motion_type
        # Composite motion: when non-empty, the listed motion models are
        # applied *sequentially* in k-space (each contributes its own per-PE
        # -line perturbation), producing mixed patterns no single type can —
        # e.g. ['rigid', 'periodic', 'random_shot'] = bulk drift +
        # respiratory bob + sparse spikes. Empty → single ``motion_type``.
        self.motion_composite = list(motion_composite) if motion_composite else []
        # Sustained motion-amplitude multiplier (translation/rotation/amplitude,
        # NOT frequency). This is a *constant floor*, not a schedule: the
        # degradation must stay large enough throughout to keep the input far
        # from the target — annealing down to a mild regime would let the
        # near-clean input leak the target (identity collapse) at the end of
        # training. Set >1 to harden; 1.0 = nominal.
        self._motion_severity = float(max(motion_severity, 0.0))
        self.snr_range = snr_range
        self.max_translation_mm = max_translation_mm
        self.max_rotation = max_rotation
        self.motion_amplitude_mm = motion_amplitude_mm
        self.motion_frequency = motion_frequency
        self.elastic_modes = elastic_modes
        self.b0_strength = b0_strength
        self.b1_strength = b1_strength
        self.acceleration = acceleration
        self.gibbs_truncation = gibbs_truncation
        # The former unset default (rows, dim -2) is the readout on M4Raw, so an
        # undersampling twin must name its axis; a twin that never masks keeps none.
        self.undersampling_line_axis: str | None = None
        self.undersampling_line_dim: int | None = None
        if mask_axis is not None:
            self.undersampling_line_axis = line_axis_for(mask_axis, phase_encode_axis)
            self.undersampling_line_dim = LINE_AXIS_DIM[self.undersampling_line_axis]
        elif enable_undersampling and acceleration > 1.0:
            raise ValueError(_MASK_AXIS_REQUIRED)
        self.center_fraction = float(center_fraction)
        if enable_undersampling and acceleration > 1.0:
            require_realisable_acceleration(
                acceleration,
                self.undersampling_line_count,
                self.center_fraction,
                rung="physics.digital_twin.acceleration",
            )

        self.enable_motion = enable_motion
        self.enable_b0 = enable_b0
        self.enable_b1 = enable_b1
        self.enable_undersampling = enable_undersampling
        self.enable_gibbs = enable_gibbs
        self.enable_chemical_shift = enable_chemical_shift
        self.chemical_shift_hz = chemical_shift_hz
        self.enable_eddy_current = enable_eddy_current
        self.eddy_strength = eddy_strength
        self.enable_spike_noise = enable_spike_noise
        self.spike_probability = spike_probability
        self.enable_rf_crosstalk = enable_rf_crosstalk
        self.crosstalk_fraction = crosstalk_fraction

        self.enable_b0_distortion = enable_b0_distortion
        self.b0_dwell_time = b0_dwell_time
        self.enable_gradient_nonlinearity = enable_gradient_nonlinearity
        self.gradient_nonlinearity_severity = gradient_nonlinearity_severity
        self.enable_rf_zipper = enable_rf_zipper
        self.rf_zipper_location = rf_zipper_location
        self.rf_zipper_intensity = rf_zipper_intensity
        self.enable_magic_angle = enable_magic_angle
        self.magic_angle_te = magic_angle_te
        self.magic_angle_t2_base = magic_angle_t2_base
        self.magic_angle_t2_magic = magic_angle_t2_magic
        self.magic_angle_collagen_fraction = magic_angle_collagen_fraction
        self.magic_angle_tissue_class = magic_angle_tissue_class

        # Markers have no lipid content (CuSO4/MnCl2 phantoms): if True, chemical
        # shift is applied to anatomy ONLY and embedded markers are added pristine afterwards.
        self.marker_is_water_only = marker_is_water_only
        # Multi-contrast embedder returns per-channel marker_prior.
        self.per_channel_marker_prior = per_channel_marker_prior
        # 3-D inputs use one motion trajectory per subject instead
        # of independent per-slice motion.
        self.coherent_3d_motion = coherent_3d_motion
        # Conditions the stage-5 registry operators and owns the native stages' field, dwell,
        # shift model, fat shift and fat fraction; None keeps every stage on its own knobs.
        self.scanner_profile = scanner_profile
        self._b0_sequence = "epi"
        if scanner_profile is not None:
            _reject_profile_conflicts(scanner_profile, im_size, b0_dwell_time, chemical_shift_hz)
            # Resolved here so a non-Cartesian profile fails at build, not mid-training.
            if enable_b0_distortion or "b0_geometric_distortion" in (
                progressive_degradations or []
            ):
                self._b0_sequence = b0_shift_sequence(scanner_profile.sequence)
            if scanner_profile.geometry.mode is AcquisitionMode.VOLUME_3D:
                self._reject_volume_native_stages()

        # Range configurations for progressive cold diffusion
        self.progressive_degradations = progressive_degradations or []
        self.degradation_ranges = degradation_ranges or {}
        # Severity ramp shape over diffusion timesteps -- the counterpart of
        # undersampling's schedule_type.
        self.degradation_schedule = str(
            getattr(degradation_schedule, "value", degradation_schedule)
        )
        self.degradation_schedules = {
            k: str(getattr(v, "value", v)) for k, v in (degradation_schedules or {}).items()
        }
        self.degradation_schedule_power = float(degradation_schedule_power)

        # The one owner of every name and range rule on these knobs (twin_levels).
        validate_degradation_knobs(
            progressive_degradations=self.progressive_degradations,
            degradation_ranges=self.degradation_ranges,
            degradation_schedules=self.degradation_schedules,
            severity_axes=severity_axes or {},
        )
        # Registry-only names are applied as standalone operators after the
        # native pipeline (see the forward pass). A name present in BOTH banks —
        # b0, gibbs, chemical_shift, gradient_nonlinearity, magic_angle — is
        # handled natively, because the native stage is diffusion-coupled and
        # already wired; applying the registry copy as well would corrupt twice
        # at one severity. Native therefore wins, and this tuple is the
        # difference, not the intersection.
        self._registry_degradations: tuple[str, ...] = tuple(
            d for d in self.progressive_degradations if d not in NATIVE_DEGRADATION_AXES
        )
        # Set only inside isolated(); every other axis then reads an effective cf of 0.
        self._isolated_axis: str | None = None
        self._local = self._resolve_severity_axes(severity_axes or {})
        if motion_type not in _MOTION_SIMULATORS:
            raise ValueError(
                f"Unknown motion_type={motion_type!r}. Valid: {list(_MOTION_SIMULATORS)}"
            )
        bad = [m for m in self.motion_composite if m not in _MOTION_SIMULATORS]
        if bad:
            raise ValueError(
                f"Unknown motion_composite entries {bad}. Valid: {list(_MOTION_SIMULATORS)}"
            )

        self.embedder = CornerFiducialEmbedder(
            im_size=im_size,
            marker_type=marker_type,
            per_channel_marker_prior=per_channel_marker_prior,
        )

        # Binary k-space sampling mask from the most recent forward pass when
        # undersampling is active, else None. Reconstruction strategies read it
        # to drive the model's data-consistency layers (see
        # ``simulator_builder.undersampling_mask_kwargs``).
        self.last_undersampling_mask: torch.Tensor | None = None
        # Applied B0 field (Hz) + dominant PE pixel-shift field, exposed for
        # field self-consistency scoring; only populated when B0 geometric
        # distortion fires this pass (see forward + _score_field). After a
        # multislice_2d forward both stay in the folded (B*D, ...) slice layout.
        self.last_b0_field: torch.Tensor | None = None
        self.last_pe_shift_field: torch.Tensor | None = None
        self.last_elastic_displacement_px: torch.Tensor | None = None

        # The physical frame the mm and Hz knobs are read in; use_acquisition() re-reads it.
        self.voxel_spacing_source = voxel_spacing_source
        self.declared_voxel_spacing_mm = voxel_spacing_mm
        self.arm_name = arm_name
        self.native_matrix: tuple[int, int] | None = None
        self.use_acquisition()

        logger.info("[DigitalTwinSimulator] %s", self.realised_levels())

    undersampling_line_count = property(_realised_levels.undersampling_line_count)

    _resolve_severity_axes = _severity._resolve_severity_axes

    severity_axes_provenance = _severity.severity_axes_provenance

    _operating_acceleration = _realised_levels._operating_acceleration

    _mask_levels = _realised_levels._mask_levels

    _axis_levels = _realised_levels._axis_levels

    realised_levels = _realised_levels.realised_levels

    @property
    def marker_mask(self) -> torch.Tensor:
        """Binary mask highlighting marker regions [1, 1, H, W]."""
        return self.embedder.marker_mask

    _get_effective_cf = _severity._get_effective_cf

    def use_acquisition(
        self,
        voxel_spacing_mm: tuple[float, float] | None = None,
        native_matrix: tuple[int, int] | None = None,
    ) -> None:
        """Set the voxel size and the pre-truncation matrix the next calls are read at.

        ``voxel_spacing_mm`` is the loader's per-sample stamp (``None``: none); it is resolved
        by ``voxel_spacing_source``. ``native_matrix`` is the matrix the acquisition was made
        at when ``data.sampling.kspace_truncation`` cut it; ``None`` takes ``im_size``.
        """
        self.voxel_spacing_mm, self.fov_source = resolve_voxel_spacing(
            self.voxel_spacing_source,
            self.declared_voxel_spacing_mm,
            voxel_spacing_mm,
        )
        self.native_matrix = None if native_matrix is None else tuple(native_matrix)

    @property
    def max_translation(self) -> float:
        """Max rigid translation in pixels at the resolved voxel size."""
        return mm_to_pixels(self.max_translation_mm, self.voxel_spacing_mm)

    @property
    def motion_amplitude(self) -> float:
        """Peak motion displacement in pixels at the resolved voxel size."""
        return mm_to_pixels(self.motion_amplitude_mm, self.voxel_spacing_mm)

    @property
    def native_readout(self) -> int:
        """Readout length of the acquisition before any k-space truncation."""
        return int((self.native_matrix or self.im_size)[-1])

    @property
    def readout_dwell_s(self) -> float:
        """ADC dwell: the profile's at the native readout length, else ``b0_dwell_time``."""
        if self.scanner_profile is None:
            return self.b0_dwell_time
        return self.scanner_profile.readout_dwell_s(self.native_readout)

    @property
    def chemical_shift_pixels(self) -> float:
        """Fat-water shift in twin pixels: Hz x readout length x native dwell."""
        profile = self.scanner_profile
        if profile is not None:  # the profile's own shift, at its native readout length
            return profile.chemical_shift_max_px() * self.im_size[-1] / self.native_readout
        return self.chemical_shift_hz * self.im_size[-1] * self.b0_dwell_time

    def _b0_field_scale(self) -> float:
        """Off-resonance scale ``B0 / 3 T`` of the profile; 1.0 without one."""
        return 1.0 if self.scanner_profile is None else self.scanner_profile.b0_field_scale()

    @property
    def acquisition_geometry(self) -> AcquisitionGeometry | None:
        """The geometry the scanner profile declares; ``None`` without a profile."""
        return None if self.scanner_profile is None else self.scanner_profile.geometry

    _input_geometry = _forward_pass._input_geometry

    _reject_volume_native_stages = _forward_pass._reject_volume_native_stages

    _schedule_for = _severity._schedule_for

    severity_at_timestep = _severity.severity_at_timestep

    isolated = _severity.isolated

    @classmethod
    def from_config(
        cls,
        dt: DigitalTwinConfig,
        im_size: tuple[int, int],
        *,
        field_strength_t: float | None = None,
        phase_encode_axis: int | None = None,
        arm_name: str | None = None,
    ) -> DigitalTwinSimulator:
        """Build a simulator from a ``DigitalTwinConfig`` (the SSOT mapping).

        Single source of truth for config→simulator, used by both
        ``build_simulator_from_config`` (VF strategies) and the transversal
        ``DigitalTwinDegradation`` data transform, so the two never drift.
        ``field_strength_t`` is ``physics.field_strength``, the B0 of the profile a
        declared ``dt.acquisition`` block builds; it is required when the block is.
        ``phase_encode_axis`` is ``data.acquisition.phase_encode_axis``, which
        ``physics.digital_twin.mask_axis`` resolves through.
        """
        acquisition = dt.acquisition
        profile = None
        if acquisition is not None:
            if field_strength_t is None:
                raise ValueError(
                    "physics.digital_twin.acquisition is declared, so the twin needs "
                    "physics.field_strength (the profile's B0): pass field_strength_t."
                )
            from spectramr.infrastructure.physics.scanner_profile import ScannerProfile

            profile = ScannerProfile.from_acquisition_config(
                acquisition, field_strength_t=field_strength_t
            )
        simulator = cls(
            scanner_profile=profile,
            im_size=im_size,
            marker_type=dt.marker_type,
            motion_type=dt.motion_type,
            motion_composite=list(dt.motion_composite),
            motion_severity=dt.motion_severity,
            progressive_degradations=list(dt.progressive_degradations),
            degradation_ranges=dict(dt.degradation_ranges),
            degradation_schedule=dt.degradation_schedule,
            degradation_schedules=dict(dt.degradation_schedules),
            degradation_schedule_power=dt.degradation_schedule_power,
            severity_axes=dict(dt.severity_axes),
            snr_range=(dt.snr_min, dt.snr_max),
            noise_covariance=dt.noise_covariance,
            max_translation_mm=dt.max_translation_mm,
            max_rotation=dt.max_rotation,
            motion_amplitude_mm=dt.motion_amplitude_mm,
            motion_frequency=dt.motion_frequency,
            elastic_modes=dt.elastic_modes,
            b0_strength=dt.b0_strength,
            b1_strength=dt.b1_strength,
            acceleration=dt.acceleration,
            mask_axis=dt.mask_axis,
            phase_encode_axis=phase_encode_axis,
            center_fraction=dt.center_fraction,
            gibbs_truncation=dt.gibbs_truncation,
            enable_motion=dt.enable_motion,
            enable_b0=dt.enable_b0,
            enable_b1=dt.enable_b1,
            enable_undersampling=dt.enable_undersampling,
            enable_gibbs=dt.enable_gibbs,
            enable_chemical_shift=dt.enable_chemical_shift,
            chemical_shift_hz=dt.chemical_shift_hz,
            voxel_spacing_source=dt.voxel_spacing_source,
            voxel_spacing_mm=dt.voxel_spacing_mm,
            arm_name=arm_name,
            enable_eddy_current=dt.enable_eddy_current,
            eddy_strength=dt.eddy_strength,
            enable_spike_noise=dt.enable_spike_noise,
            spike_probability=dt.spike_probability,
            enable_rf_crosstalk=dt.enable_rf_crosstalk,
            crosstalk_fraction=dt.crosstalk_fraction,
            enable_b0_distortion=dt.enable_b0_distortion,
            b0_dwell_time=dt.b0_dwell_time,
            enable_gradient_nonlinearity=dt.enable_gradient_nonlinearity,
            gradient_nonlinearity_severity=dt.gradient_nonlinearity_severity,
            enable_rf_zipper=dt.enable_rf_zipper,
            rf_zipper_location=dt.rf_zipper_location,
            rf_zipper_intensity=dt.rf_zipper_intensity,
            enable_magic_angle=dt.enable_magic_angle,
            magic_angle_te=dt.magic_angle_te,
            magic_angle_t2_base=dt.magic_angle_t2_base,
            magic_angle_t2_magic=dt.magic_angle_t2_magic,
            magic_angle_collagen_fraction=dt.magic_angle_collagen_fraction,
        )
        # Refuse an unrealisable OOD rung at build, not at the first validation pass.
        for index, rung in enumerate(dt.ood_acceleration_range or []):
            require_realisable_acceleration(
                rung,
                simulator.undersampling_line_count,
                simulator.center_fraction,
                rung=f"physics.digital_twin.ood_acceleration_range[{index}]",
            )
        return simulator

    def set_motion_severity(self, severity: float) -> None:
        """Set the constant amplitude multiplier applied to every motion model.

        ``severity=1.0`` is nominal; >1 amplifies, <1 attenuates. Affects
        translation, rotation and amplitude (NOT frequency, which is a rate).
        This is a sustained floor — keep it large enough that the corrupted
        input never collapses toward the clean target (see __init__).
        """
        self._motion_severity = float(max(severity, 0.0))

    at_acceleration = _severity.at_acceleration

    at_severity = _severity.at_severity

    def degrade_at(
        self,
        clean_anatomy: torch.Tensor,
        t: int | float,
        num_timesteps: int,
        *,
        degradation_only: bool = True,
        snr_target: float | None = None,
        coil_sensitivities: torch.Tensor | None = None,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Timestep-indexed forward operator :math:`D(x_0, t)` for diffusion.

        Maps a diffusion timestep ``t in [0, num_timesteps]`` to the
        ``corruption_factor`` ``cf = t / num_timesteps`` and returns ONLY the
        corrupted image. This is the seam that lets a (cold-)diffusion strategy
        use the twin as its degradation operator: with motion coupled to
        ``cf``, ``degrade_at(x, 0, T) ≈ x`` and ``degrade_at(x, T, T)`` is the
        fully-corrupted endpoint at the constant ``motion_severity`` floor. The
        same ``t`` should populate the conditioning context's ``diffusion_t``
        so the network is told the operator level.
        """
        if num_timesteps <= 0:
            raise ValueError(f"num_timesteps must be positive, got {num_timesteps}")
        cf = min(max(float(t) / float(num_timesteps), 0.0), 1.0)
        corrupted, _marker, _clean = self.forward(
            clean_anatomy,
            snr_target=snr_target,
            coil_sensitivities=coil_sensitivities,
            corruption_factor=cf,
            degradation_only=degradation_only,
            seed=seed,
        )
        return corrupted

    _apply_single_motion = _forward_pass._apply_single_motion

    _apply_motion = _forward_pass._apply_motion

    def forward(
        self,
        clean_anatomy: torch.Tensor,
        snr_target: float | None = None,
        coil_sensitivities: torch.Tensor | None = None,
        corruption_factor: float = TRAINING_CORRUPTION_FACTOR,
        degradation_only: bool = False,
        external_b0_field: torch.Tensor | None = None,
        seed: int | None = None,
        geometry: AcquisitionGeometry | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the full Digital Twin forward model (optionally seeded).

        ``seed`` makes the whole pipeline deterministic: the same
        ``(clean_anatomy, corruption_factor, seed)`` yields the same corrupted
        output, batch after batch and process after process. Every stochastic
        stage — the motion poses, the B0/B1 field draws, the undersampling mask,
        the spike/zipper phases, the magic-angle fibre patches, the AWGN — reads
        the *global* torch RNG, so the seed is applied by forking the RNG for the
        duration of the call (``torch.random.fork_rng``) and re-seeding it inside
        the fork. Nothing leaks back out: a caller's RNG stream is untouched, so
        seeding the simulator cannot perturb dataloader shuffling or dropout.

        ``seed=None`` (the default) draws a seed from the run's ``twin_degradation`` stream
        (``core.seeding``); with no run plan installed it keeps the legacy behaviour of drawing from
        the ambient global RNG — training paths want fresh corruption each step;
        it is the *sweep* that needs reproducibility.

        Handles single-coil, multi-coil, and multi-contrast data:
          - Single-coil (C=1): standard pipeline.
          - Multi-coil (C>1 + coil_sensitivities): RSS coil-combine
            to image space, embed markers, then re-expand per-coil
            via coil sensitivity maps.
          - Multi-contrast (C>1, no coil maps): per-contrast
            intensity-matched marker embedding.

        A volume is read only in the canonical ``(B, C, D, H, W)`` layout (dim -3 the
        slice or kz axis) and only with an acquisition mode, from ``geometry`` or the
        scanner profile (not both). ``multislice_2d`` runs the native stages on each slice
        as its own 2-D sample and the registry axes on the stack; ``volume_3d`` runs the
        registry axes and the receiver noise only, and raises on any enabled native stage.

        Args:
            clean_anatomy: Clean complex image [B, C, H, W], or [B, C, D, H, W] with a mode.
            snr_target: Target power SNR in dB.  If None, sampled from snr_range.
            coil_sensitivities: Optional [1|B, C, H, W] complex coil
                sensitivity maps ([B, C, D, H, W] for a stack).  When provided,
                triggers multi-coil marker embedding.
            geometry: The acquisition of a 5-D input when no scanner profile declares it.

        Returns:
            corrupted_image: Fully corrupted joint image [B, C, H, W].
            marker_prior: Ideal marker (contrast-scaled) [1, 1, H, W].
            joint_clean: Clean anatomy + markers (for supervision).
        """
        if seed is None:
            seed = draw_call_seed()

        with rng_scope(clean_anatomy.device, seed):
            return self._forward_impl(
                clean_anatomy,
                snr_target=snr_target,
                coil_sensitivities=coil_sensitivities,
                corruption_factor=corruption_factor,
                degradation_only=degradation_only,
                external_b0_field=external_b0_field,
                seed=int(seed),
                geometry=geometry,
            )

    _forward_impl = _forward_pass._forward_impl

    _native_stages = _forward_pass._native_stages

    _add_receiver_noise = _receiver_noise._add_receiver_noise

    _apply_registry_axes = _registry_axes._apply_registry_axes


__all__ = ["DigitalTwinSimulator"]
