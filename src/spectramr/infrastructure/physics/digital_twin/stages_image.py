"""Stage 2b: image-space distortions applied to the joint image before the FFT."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.digital_twin.image_geometry import (
    simulate_b0_geometric_distortion,
    simulate_gradient_nonlinearity,
)
from spectramr.infrastructure.physics.digital_twin.magic_angle import simulate_magic_angle


def apply_image_space_stages(
    self,
    joint_image: torch.Tensor,
    cf: float,
    external_b0_field: torch.Tensor | None,
) -> torch.Tensor:
    # ────────────────────────────────────────────────────
    # STEP 2b: Image-space physical degradations (BEFORE FFT)
    # ────────────────────────────────────────────────────

    # B0 geometric distortion (EPI: voxel shifting along FE and PE)
    if self.enable_b0_distortion:
        joint_image, b0_map, pe_shift = simulate_b0_geometric_distortion(
            joint_image,
            self.im_size,
            dwell_time=self.readout_dwell_s,
            b0_strength=self.b0_strength
            * self._b0_field_scale()
            * self._get_effective_cf("b0_distortion", cf),
            return_field=True,
            # When a REAL B0 map is supplied (e.g. derived from multi-echo
            # data), apply it verbatim so the field-scoring grades the model
            # against a real off-resonance pattern (VF real-reference seam).
            external_b0_field=external_b0_field,
            # EPI without a profile: the VF tracker scores the PE shift, which only
            # EPI produces. With one, the profile's sequence picks the shift model.
            sequence=self._b0_sequence,
        )
        # Expose the applied field so a tracker's estimate can be SCORED
        # against it (field self-consistency, not just image recon) — see
        # ConcreteVirtualFiducialStrategy._score_field. Without this the
        # B0-bias qMRI claim is structurally untestable (the field was
        # discarded). `b0_map` is Hz; `pe_shift` is the dominant pixel
        # displacement the EPI tracker recovers.
        self.last_b0_field = b0_map.detach()
        self.last_pe_shift_field = pe_shift.detach()

    # Gradient non-linearity (barrel/pincushion warping)
    if self.enable_gradient_nonlinearity:
        joint_image = simulate_gradient_nonlinearity(
            joint_image,
            self.im_size,
            severity=self.gradient_nonlinearity_severity
            * self._get_effective_cf("gradient_nonlinearity", cf),
        )

    # Magic angle T2 modulation (collagen near 54.7°).
    # tissue_class gates non-MSK protocols
    # (e.g. brain), and the foreground_mask (anatomy support from the
    # embedder marker_mask) restricts the collagen patches so they
    # don't hit marker pixels.
    if self.enable_magic_angle:
        mcf = self._get_effective_cf("magic_angle", cf)
        # Build the anatomy-support mask from the embedder; the embedded
        # markers' mask is the complement of the anatomy support.
        anatomy_mask = 1.0 - self.embedder.marker_mask  # [1, 1, H, W]
        joint_image = simulate_magic_angle(
            joint_image,
            self.im_size,
            te=self.magic_angle_te,
            t2_base=self.magic_angle_t2_base,
            t2_magic=self.magic_angle_t2_base
            + (self.magic_angle_t2_magic - self.magic_angle_t2_base) * mcf,
            collagen_fraction=self.magic_angle_collagen_fraction,
            tissue_class=self.magic_angle_tissue_class,
            foreground_mask=anatomy_mask,
        )

    return joint_image
