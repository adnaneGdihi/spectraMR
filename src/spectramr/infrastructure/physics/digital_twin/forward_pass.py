"""The twin's forward pass: geometry checks, motion dispatch and the staged native pipeline."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
    resolve_geometry,
)
from spectramr.infrastructure.physics.digital_twin.levels import (
    _KSPACE_3D,
    _NATIVE_STAGE_FLAGS,
    _SIZE_BOUND_STAGES,
    _fold_slices,
    _unfold_slices,
)
from spectramr.infrastructure.physics.digital_twin.motion import (
    simulate_elastic_motion,
    simulate_periodic_motion,
    simulate_random_shot_motion,
    simulate_rigid_motion_kspace,
)
from spectramr.infrastructure.physics.digital_twin.native_route import native_forward
from spectramr.infrastructure.physics.digital_twin.rf_interference import simulate_rf_crosstalk
from spectramr.infrastructure.physics.digital_twin.stages_embed import embed_markers
from spectramr.infrastructure.physics.digital_twin.stages_image import apply_image_space_stages
from spectramr.infrastructure.physics.digital_twin.stages_kspace import apply_kspace_stages
from spectramr.infrastructure.physics.digital_twin.voxel_spacing import warn_default_spacing
from spectramr.infrastructure.physics.fft_ops import fftnc, ifft2c, ifftnc


def _input_geometry(
    self, x: torch.Tensor, geometry: AcquisitionGeometry | None
) -> AcquisitionGeometry:
    """The acquisition ``x`` came from: the per-call geometry or the profile's, never both."""
    if geometry is not None and self.scanner_profile is not None:
        raise ValueError(
            "forward(geometry=...) and physics.digital_twin.acquisition both declare the "
            "acquisition; the scanner profile carries its geometry, so pass one, not both"
        )
    return resolve_geometry(x, geometry if geometry is not None else self.acquisition_geometry)


def _reject_volume_native_stages(self, *inputs: str) -> None:
    """volume_3d has no native-stage implementation yet; ``inputs`` names native-only inputs."""
    stages = [s for s, flag in _NATIVE_STAGE_FLAGS.items() if getattr(self, flag)]
    if stages or inputs:
        raise ValueError(
            f"volume_3d input: native twin stage(s) {stages} and input(s) {list(inputs)} "
            "have no 3-D implementation until the degradation-bank consolidation "
            "(TODO/plan_degradation_bank_consolidation.md). Disable them and use the "
            "registry axes (progressive_degradations), or declare multislice_2d."
        )


def _apply_single_motion(
    self, kspace: torch.Tensor, motion_type: str, cf: float = 1.0
) -> torch.Tensor:
    """Apply one motion model, scaled by severity AND corruption_factor.

    ``cf`` (the diffusion ``corruption_factor``) is routed through
    ``_get_effective_cf`` exactly like every other degradation, so the
    forward operator is continuous to identity at ``cf=0`` (required for
    cold-diffusion ``D(x, 0) = x``). At the VF default ``cf=1.0`` this is a
    no-op and motion stays at the constant ``motion_severity`` floor.
    """
    s = self._motion_severity * self._get_effective_cf("motion", cf)
    if motion_type == "rigid":
        return simulate_rigid_motion_kspace(
            kspace,
            max_translation=self.max_translation * s,
            max_rotation=self.max_rotation * s,
        )
    elif motion_type == "periodic":
        return simulate_periodic_motion(
            kspace,
            amplitude=self.motion_amplitude * s,
            frequency=self.motion_frequency,
        )
    elif motion_type == "random_shot":
        return simulate_random_shot_motion(kspace, max_shift=self.motion_amplitude * s)
    elif motion_type == "elastic":
        sink: dict[str, torch.Tensor] = {}
        out = simulate_elastic_motion(
            kspace,
            im_size=self.im_size,
            num_modes=self.elastic_modes,
            amplitude=self.motion_amplitude * s,
            displacement_out=sink,
        )
        self.last_elastic_displacement_px = sink["px"]
        return out
    else:
        raise ValueError(f"Unknown motion_type: {motion_type!r}")


def _apply_motion(self, anatomy_kspace: torch.Tensor, cf: float = 1.0) -> torch.Tensor:
    """Dispatch to the configured motion model(s).

    When ``motion_composite`` is set, each listed model is applied in
    sequence (composing in k-space); otherwise the single ``motion_type``
    is used. The constant ``motion_severity`` floor and the diffusion
    ``corruption_factor`` (``cf``) both scale every model.
    """
    models = self.motion_composite or [self.motion_type]
    kspace = anatomy_kspace
    for motion_type in models:
        kspace = self._apply_single_motion(kspace, motion_type, cf)
    return kspace


def _forward_impl(
    self,
    clean_anatomy: torch.Tensor,
    snr_target: float | None = None,
    coil_sensitivities: torch.Tensor | None = None,
    corruption_factor: float = 1.0,
    degradation_only: bool = False,
    external_b0_field: torch.Tensor | None = None,
    seed: int | None = None,
    geometry: AcquisitionGeometry | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Body of :meth:`forward` (see it for the contract); ``seed`` is the registry master seed."""
    # corruption_factor (cf) is the single diffusion-time knob; it drives
    # EVERY degradation (motion included) via _get_effective_cf so the
    # operator is continuous to identity at cf=0. cf=1.0 (VF default) is a
    # no-op leaving the constant motion_severity floor in force.
    cf = corruption_factor

    # Clear any mask/field captured by a previous call; only repopulated
    # below if the corresponding degradation fires this pass (never leak a
    # stale reference into the next batch's field/mask scoring).
    self.last_undersampling_mask = None
    self.last_b0_field = None
    self.last_pe_shift_field = None
    self.last_elastic_displacement_px = None

    warn_default_spacing(self.fov_source, self.arm_name)  # here: this batch is read at it
    mode = self._input_geometry(clean_anatomy, geometry).mode
    if mode is AcquisitionMode.SLICE_2D:
        routed = native_forward(
            self, clean_anatomy, snr_target=snr_target, coil_sensitivities=coil_sensitivities,
            cf=cf, degradation_only=degradation_only, external_b0_field=external_b0_field,
            seed=int(seed), geometry=geometry,
        )  # fmt: skip
        if routed is not None:
            corrupted, marker, clean = routed
            return self._apply_registry_axes(corrupted, cf, seed, geometry), marker, clean
    size_bound = (not degradation_only) or any(
        getattr(self, _NATIVE_STAGE_FLAGS[stage]) for stage in _SIZE_BOUND_STAGES
    )
    if (
        mode is not AcquisitionMode.VOLUME_3D
        and size_bound
        and tuple(clean_anatomy.shape[-2:]) != tuple(self.im_size)
    ):
        raise ValueError(
            f"Twin im_size={tuple(self.im_size)} but the input's in-plane size is "
            f"{tuple(clean_anatomy.shape[-2:])}. Set the twin's im_size to the slice size."
        )
    if mode is AcquisitionMode.VOLUME_3D:
        inputs = {
            "markers (degradation_only=False)": not degradation_only,
            "coil_sensitivities": coil_sensitivities is not None,
            "external_b0_field": external_b0_field is not None,
        }
        self._reject_volume_native_stages(*(k for k, given in inputs.items() if given))
        kspace = fftnc(clean_anatomy, _KSPACE_3D)
        kspace = self._add_receiver_noise(kspace, snr_target, cf, (-4, -3, -2, -1))
        corrupted_image = ifftnc(kspace, _KSPACE_3D)
        marker_prior = torch.zeros_like(clean_anatomy[:, :1])
        joint_clean = clean_anatomy
    elif mode is AcquisitionMode.MULTISLICE_2D:
        b, d = clean_anatomy.shape[0], clean_anatomy.shape[2]
        corrupted_image, marker_prior, joint_clean = self._native_stages(
            _fold_slices(clean_anatomy),
            snr_target,
            _fold_slices(coil_sensitivities),
            cf,
            degradation_only,
            _fold_slices(external_b0_field),
            depth=d,
        )
        corrupted_image = _unfold_slices(corrupted_image, b, d)
        marker_prior = _unfold_slices(marker_prior, b, d)
        joint_clean = _unfold_slices(joint_clean, b, d)
    else:
        corrupted_image, marker_prior, joint_clean = self._native_stages(
            clean_anatomy,
            snr_target,
            coil_sensitivities,
            cf,
            degradation_only,
            external_b0_field,
            depth=None,
        )
    corrupted_image = self._apply_registry_axes(corrupted_image, cf, seed, geometry)
    return corrupted_image, marker_prior, joint_clean


def _native_stages(
    self,
    clean_anatomy: torch.Tensor,
    snr_target: float | torch.Tensor | None,
    coil_sensitivities: torch.Tensor | None,
    cf: float,
    degradation_only: bool,
    external_b0_field: torch.Tensor | None,
    *,
    depth: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stages 0-4 on ``(N, C, H, W)``; ``depth`` is the slice count when N = B*D folds a stack."""
    joint_image, marker_prior, joint_clean = embed_markers(
        self, clean_anatomy, coil_sensitivities, cf, degradation_only, depth
    )
    joint_image = apply_image_space_stages(self, joint_image, cf, external_b0_field)
    joint_kspace = apply_kspace_stages(
        self, joint_image, marker_prior, snr_target, cf, external_b0_field, depth
    )
    # ────────────────────────────────────────────────────
    # STEP 4: Reconstruct + image-space effects
    # ────────────────────────────────────────────────────
    corrupted_image = ifft2c(joint_kspace)

    # 4b. RF crosstalk (multi-slice signal bleeding)
    if self.enable_rf_crosstalk:
        corrupted_image = simulate_rf_crosstalk(
            corrupted_image,
            crosstalk_fraction=self.crosstalk_fraction * self._get_effective_cf("rf_crosstalk", cf),
        )

    return corrupted_image, marker_prior, joint_clean
