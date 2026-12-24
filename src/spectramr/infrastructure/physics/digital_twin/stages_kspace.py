"""Stage 3: B1, then the k-space artefacts, receiver noise and undersampling."""

from __future__ import annotations

from spectramr.infrastructure.physics.digital_twin.fields import (
    simulate_b0_inhomogeneity,
    simulate_b1_bias_field,
)
from spectramr.infrastructure.physics.digital_twin.kspace_phase import (
    simulate_chemical_shift,
    simulate_eddy_current,
    simulate_gibbs_ringing,
)
from spectramr.infrastructure.physics.digital_twin.rf_interference import (
    simulate_rf_zipper,
    simulate_spike_noise,
)
from spectramr.infrastructure.physics.digital_twin.undersampling import simulate_undersampling
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c


def apply_kspace_stages(
    self,
    joint_image: torch.Tensor,  # noqa: F821
    marker_prior: torch.Tensor,  # noqa: F821
    snr_target: float | torch.Tensor | None,  # noqa: F821
    cf: float,
    external_b0_field: torch.Tensor | None,  # noqa: F821
    depth: int | None,
) -> torch.Tensor:  # noqa: F821
    # ────────────────────────────────────────────────────
    # STEP 3: Scanner artifacts in k-space (affect BOTH)
    # ────────────────────────────────────────────────────
    # B1+ transmit non-uniformity changes the excited magnetisation, so it acts on
    # the signal before reception: the receiver noise added below is not modulated.
    if self.enable_b1:
        joint_image = simulate_b1_bias_field(
            joint_image,
            self.im_size,
            strength=self.b1_strength * self._get_effective_cf("b1", cf),
            b0_T=None if self.scanner_profile is None else self.scanner_profile.b0_T,
        )
    joint_kspace = fft2c(joint_image)

    # 3a. B0 inhomogeneity (spatially-varying phase)
    if self.enable_b0:
        joint_kspace = simulate_b0_inhomogeneity(
            joint_kspace,
            self.im_size,
            strength=self.b0_strength * self._b0_field_scale() * self._get_effective_cf("b0", cf),
            external_b0_field=external_b0_field,
        )
        # Expose the REAL B0 (Hz) as the field-scoring reference even on the
        # phase path (no geometric distortion) — _score_field grades the
        # model's field estimate against it.
        if external_b0_field is not None and self.last_b0_field is None:
            self.last_b0_field = external_b0_field.detach()

    # 3c. Gibbs ringing (k-space truncation)
    if self.enable_gibbs and self.gibbs_truncation < 1.0:
        gibbs_cf = self._get_effective_cf("gibbs", cf)
        gibbs_val = 1.0 - (1.0 - self.gibbs_truncation) * gibbs_cf
        if gibbs_val < 1.0:
            joint_kspace = simulate_gibbs_ringing(joint_kspace, truncation_fraction=gibbs_val)

    # 3d. Chemical shift (fat-water displacement).
    # Water-only markers (CuSO4/MnCl2) have
    # no lipid content; if marker_is_water_only is True we apply the
    # shift to the *anatomy* only and re-add the marker prior so it
    # is not duplicated by a spurious shifted ghost.
    if self.enable_chemical_shift:
        profile = self.scanner_profile
        shift_px = self.chemical_shift_pixels * self._get_effective_cf("chemical_shift", cf)
        # The primitive's own default (0.15) without a profile, the profile's otherwise.
        fat = {} if profile is None else {"fat_fraction": profile.fat_fraction}
        if self.marker_is_water_only:
            # marker_prior may be [1, 1, H, W] or [B, C, H, W].
            joint_image_back = ifft2c(joint_kspace)
            mp = marker_prior
            if mp.shape != joint_image_back.shape:
                mp = mp.expand_as(joint_image_back)
            anatomy_only = joint_image_back - mp
            anatomy_k = simulate_chemical_shift(
                fft2c(anatomy_only),
                self.im_size,
                shift_pixels=shift_px,
                **fat,
            )
            anatomy_shifted = ifft2c(anatomy_k)
            joint_kspace = fft2c(anatomy_shifted + mp)
        else:
            joint_kspace = simulate_chemical_shift(
                joint_kspace,
                self.im_size,
                shift_pixels=shift_px,
                **fat,
            )

    # 3e. Eddy currents (gradient-induced linear phase)
    if self.enable_eddy_current:
        joint_kspace = simulate_eddy_current(
            joint_kspace,
            strength=self.eddy_strength * self._get_effective_cf("eddy_current", cf),
        )

    # 3f. Spike noise (isolated k-space delta spikes)
    if self.enable_spike_noise:
        joint_kspace = simulate_spike_noise(
            joint_kspace,
            probability=self.spike_probability * self._get_effective_cf("spike_noise", cf),
        )

    # 3f2. RF zipper (coherent CW leak on single FE column)
    if self.enable_rf_zipper:
        joint_kspace = simulate_rf_zipper(
            joint_kspace,
            fe_location=self.rf_zipper_location,
            intensity_ratio=self.rf_zipper_intensity * self._get_effective_cf("rf_zipper", cf),
        )

    joint_kspace = self._add_receiver_noise(joint_kspace, snr_target, cf, (-3, -2, -1), depth=depth)

    # 3i. K-space undersampling (aliasing), LAST: the scanner records signal, spikes,
    # zipper and noise only on the lines it acquires. Capture the per-call random
    # sampling mask so reconstruction strategies can feed it to the model's
    # data-consistency layers (otherwise their DC is starved and no-ops).
    if self.enable_undersampling and self.acceleration > 1.0:
        accel_val = self._operating_acceleration(self.acceleration, cf)
        if accel_val > 1.0:
            joint_kspace, self.last_undersampling_mask = simulate_undersampling(
                joint_kspace,
                acceleration=accel_val,
                center_fraction=self.center_fraction,
                return_mask=True,
                line_dim=self.undersampling_line_dim,
            )

    return joint_kspace
