"""``KSpaceColdDiffusionGenerator.__init__`` stage: contrast conditioning, DC layer, projector, capabilities."""

import logging

from torch import nn

from spectramr.config.schemas.physics import DEFAULT_DC_METHOD, DEFAULT_DC_NOISE_SIGMA_SOURCE
from spectramr.infrastructure.physics.dc_plan import (
    dc_plan_from_kwargs,
)
from spectramr.infrastructure.physics.sense import SENSESubspaceProjector
from spectramr.models.generators.backbone_capabilities import (
    backbone_capabilities,
)
from spectramr.models.generators.kspace_cold_diffusion.dc_layer_factory import (
    build_dc_layer,
    dc_layer_model_kwargs,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.conditioning import (
    contrast_conditioning_mode,
)

logger = logging.getLogger(__name__)


def build_contrast_dc(self, out_channels, time_embedding_dim, backbone_type, kwargs):

    # Contrast conditioning: optional FiLM-style embedding for multi-contrast datasets
    # (e.g. M4Raw with T1/T2/FLAIR/PD).  Disabled by default (num_contrasts=0).
    num_contrasts = kwargs.get("num_contrasts", 0) or 0
    # No embedding the backbone never reads: it would be an untrained weight.
    self.contrast_conditioning = contrast_conditioning_mode(backbone_type, num_contrasts)
    self.num_contrasts = num_contrasts
    if self.contrast_conditioning == "embedding":
        self.contrast_embedding = nn.Embedding(self.num_contrasts, time_embedding_dim)
        nn.init.normal_(self.contrast_embedding.weight, std=0.02)

    # [PHYSICS INTEGRATION] Register Data Consistency as a submodule
    # This ensures that learnable parameters (like SoftDC's lambda_param)
    # are included in self.parameters() and hooked into the optimizer.
    self.use_dc = kwargs.get("use_dc", True)
    self.dc_method = kwargs.get("dc_method", DEFAULT_DC_METHOD)
    self.dc_weight = kwargs.get("dc_weight", 1.0)
    # Noise-simulation levels, forwarded from ``physics.data_consistency``
    # (#1525). Before that they were schema fields with no consumer: every
    # layer fell back to its own hard-coded 0.01/0.005 and a declared value
    # was silently discarded. Only the branches whose layer accepts them
    # pass them on -- ``dc_settings.DCKnobReadership`` is the SSOT for which
    # those are, and the audit reports a declaration the method cannot read.
    #
    # The defaults are 0.0, i.e. data consistency pins to the measurement
    # and nothing else. They used to be 0.01/0.005, which no arm ever
    # declared -- 0 of the corpus sets either knob, so all 68 `dc_method:
    # hard` arms simulated acquisition noise nobody chose. The level is
    # ABSOLUTE and the k-space it perturbs is log1p-compressed, so a single
    # number lands as a different corruption in every band: measured on a
    # percentile-normalised phantom at 256x256, 0.005 is 0.9% of the mean
    # |k| in the DC annulus and 23.2% in the outer one, and the training
    # level 0.01 reaches 46.5% there. That randomises the PHASE of observed
    # outer-band lines by up to 23.9 degrees -- on the bins hard DC exists
    # to hold exactly, and which the model therefore cannot correct.
    #
    # The reverse loop already disagreed: `_apply_observed_dc` is
    # `x0*(1-obs) + measurement*obs` with no noise term, so training saw
    # corrupted measurements and the validation that reports the numbers saw
    # clean ones. Electing the reverse loop's semantics (non-negotiable 17)
    # makes the two paths one mechanism again.
    #
    # The knobs stay read, so an arm that wants acquisition-noise
    # augmentation declares it and the audit still reports a declaration the
    # method cannot consume.
    self.dc_train_noise_level = float(kwargs.get("train_noise_level", 0.0))
    self.dc_eval_noise_level = float(kwargs.get("eval_noise_level", 0.0))
    self.dc_noise_type = kwargs.get("noise_type", "gaussian")
    # Where the Wiener layers' noise level comes from; 'committed' needs a
    # per-sample `measurement_noise_sigma` on every DC call (see _dc_noise_kwargs).
    self.dc_noise_sigma_source = str(
        kwargs.get("dc_noise_sigma_source", DEFAULT_DC_NOISE_SIGMA_SOURCE)
    )
    # Which layer, in which basis, or the refusal: one owner (dc_plan, proven by
    # verification/bend/construct/dc_selection). A DC-owning backbone builds none.
    backbone_owns_dc = self.backbone_type in self._IMAGE_DOMAIN_DC_BACKBONES
    dc_plan = dc_plan_from_kwargs(
        kwargs,
        backbone_owns_dc=backbone_owns_dc,
        log_scaled=self._kspace_log_scaled,
        target_channels_known=out_channels is not None,
        backbone_type=self.backbone_type,
        off_grid=self._process_off_grid,
    )
    if dc_plan.layer is None and not dc_plan.backbone_owned:
        self.use_dc = False  # use_dc: false, or a "no DC" spelling of dc_method
    self.dc_layer = (
        None
        if dc_plan.layer is None
        else build_dc_layer(
            dc_plan,
            dc_weight=self.dc_weight,
            log_scaled=bool(self._kspace_log_scaled),
            train_noise_level=self.dc_train_noise_level,
            eval_noise_level=self.dc_eval_noise_level,
            noise_type=self.dc_noise_type,
            center_fraction=self.center_fraction,
            target_channels=out_channels,
            guard_radius=kwargs.get("dc_guard_radius"),
            process=self.kspace_process,
            **dc_layer_model_kwargs(kwargs),
        )
    )

    # [PHYSICS INTEGRATION] Orthogonal Projection onto True Spatial Manifold
    self.sense_projector = SENSESubspaceProjector()
    # A classical solver in the backbone seat reads the coil maps itself and has no weights.
    inner = getattr(self.backbone, "backbone", self.backbone)
    self._classical_solver = inner if getattr(type(inner), "parameter_free", False) else None
    # The registration decides; only a "per instance" declaration defers to the backbone's knob.
    caps = backbone_capabilities(self.backbone_type)
    declared_maps = None if caps is None else caps.reads_coil_maps
    self._backbone_reads_coil_maps = (
        bool(getattr(inner, "reads_coil_maps", False)) if declared_maps is None else declared_maps
    )
    self._backbone_reads_measurement = caps is not None and caps.reads_measurement
    return backbone_owns_dc, inner
