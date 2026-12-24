"""``KSpaceColdDiffusionGenerator.forward`` stage: project_smaps."""

import logging

import torch

from spectramr.models.blocks.timestep_embedding import sinusoidal_timestep_embedding

logger = logging.getLogger(__name__)


def project_smaps(self, timesteps, B, D_dim, is_volumetric_5d, smaps, x_out):  # noqa: N803

    if is_volumetric_5d:
        # Reshape back to 5D. ``D_dim`` was unpacked from the 5D input at
        # the start of this branch — ``D`` was the legacy name and raises
        # NameError now.
        _, C_out, H_out, W_out = x_out.shape  # noqa: N806
        x_out = x_out.view(B, D_dim, C_out, H_out, W_out).permute(0, 2, 3, 4, 1)

    # The backbone's own estimate, before the coil projection and DC, for the
    # debug snapshot: the pre-DC tensor already includes the projection.
    self.last_backbone_output = x_out.detach()
    self.last_backbone_projected = None

    if smaps is not None:
        # [ROBUST MULTI-COIL MAPPING FIX]
        # Verify if x_out has mathematically compatible dimensions to be projected along the physical SENSE manifold.
        # SENSE evaluates a sum across coils. If x_out predicts discrete features (like multi-contrasts)
        # while smaps delineates analog receive coils, PyTorch will trigger a dimensional broadcast crash.
        x_out_c = x_out.shape[1] if torch.is_complex(x_out) else x_out.shape[1] // 2
        smaps_c = smaps.shape[1] if torch.is_complex(smaps) else smaps.shape[1] // 2

        if x_out_c == smaps_c or x_out_c == 1 or smaps_c == 1:
            if self._kspace_log_scaled is None:
                raise ValueError(
                    "[KSpaceColdDiffusionGenerator] smaps were passed, so the output is "
                    "projected onto the coil subspace, but kspace_log_scaled was never "
                    "supplied: the projection is linear-domain physics and cannot pick a "
                    "domain (#2488). ModelBuilder injects it from data.processing; pass "
                    "kspace_log_scaled when constructing this generator directly."
                )
            x_out = self.sense_projector(x_out, smaps, log_scaled=self._kspace_log_scaled)
            # Snapshot twin of the raw backbone: separates "unprojected view" from a real defect.
            self.last_backbone_projected = x_out.detach()
        else:
            # Tolerated for outputs that are not coils (multi-contrast heads), so it
            # must be visible: once per instance, and on the instance for provenance.
            if not self.sense_projection_bypassed:
                self.sense_projection_bypassed = True
                logger.warning(
                    "[KSpaceColdDiffusionGenerator] SENSE projection NOT applied: the prediction "
                    "has %d complex channels and the S-maps have %d.",
                    x_out_c,
                    smaps_c,
                )

    # Pre-DC prediction: the model's OWN k-space output (post-SENSE) BEFORE
    # the measurement-injecting Data Consistency layer. Exposed to the
    # strategy for OPT-IN pre-DC fidelity supervision (Experiment-11 DC-blob
    # L1+): supervising this forces the net to predict measurement-dependent
    # HF itself instead of leaning on the soft-DC-injected (always-sampled)
    # ACS centre. See DiffusionTrainingStrategy._add_pre_dc_fidelity +
    # losses.reconstruction.lambda_pre_dc_kspace (default 0.0 -> unused).
    # The gain is part of the model's own prediction, so it runs BEFORE the
    # pre-DC capture: an arm supervising ``lambda_pre_dc_kspace`` must score
    # what the model actually emits, not the output one stage earlier.
    if self.radial_band_gain is not None:
        # The gain's timestep conditioning was declared by the class and never
        # passed, so it ran as a per-annulus scalar whatever the arm asked for.
        # The embedding comes from the canonical owner rather than a tenth
        # private sinusoid; this call site has no t_emb of its own.
        gain_embedding = None
        if self.radial_band_gain.time_embed_dim:
            gain_embedding = sinusoidal_timestep_embedding(
                timesteps,
                self.radial_band_gain.time_embed_dim,
                max_timesteps=float(self.num_timesteps),
                scale=self._timestep_embedding_scale,
            )
        x_out = self.radial_band_gain(x_out, gain_embedding)

    x_pre_dc = x_out
    return x_out, x_pre_dc
