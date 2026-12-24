"""``KSpaceColdDiffusionGenerator.__init__`` stage: sampling steps, timestep scale, arch marker, horizon stamp."""

import logging

import torch

from spectramr.config.schemas.child_node import DEFAULT_BACKBONE_TYPE
from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _DEFAULT_T_SCALE,
    _RAW_STEP_BACKBONES,
    _T_SCALE_MARKER_PREFIX,
    KSPACE_GENERATOR_ARCH_VERSION,
    KSPACE_GENERATOR_ARCH_VERSION_KEY,
)
from spectramr.models.generators.kspace_cold_diffusion.legacy_markers import (
    LEGACY_MARKERS_KNOB,
    stamp_legacy_markers,
)
from spectramr.models.generators.kspace_geometry_stamp import (
    watch_geometry_rule,
)
from spectramr.models.generators.kspace_horizon_stamp import (
    CROSS_HORIZON_KNOB,
    LEGACY_TIMESTEPS_KNOB,
    stamp_horizon,
)

logger = logging.getLogger(__name__)


def build_sampling_stamps(self, num_timesteps, sampling_steps, kwargs):
    self._dc_weight = float(kwargs.get("dc_weight", 1.0))
    from spectramr.models.diffusion.kspace_process import resolve_sampling_steps

    self._sampling_steps = resolve_sampling_steps(sampling_steps, num_timesteps)
    self._sampler_name = str(kwargs.get("sampler") or kwargs.get("inference_sampler") or "cold_mri")
    # Validated at BUILD by the module that actually looks the name up, so
    # an arm naming a sampler this reverse loop cannot resolve fails now
    # rather than mid-validation (pitfall 15).
    from spectramr.models.diffusion.samplers.registry import list_available

    _known = list_available()
    if _known and self._sampler_name not in _known:
        raise ValueError(
            f"Unknown sampler {self._sampler_name!r}. Registered: "
            f"{sorted(_known)}. Declaring an unregistered name used to run "
            f"`cold_mri` silently."
        )
    # Reverse-process variant for the cold_mri sampler. Validate at BUILD
    # (pitfall #15) so an illegal YAML value fails now, not mid-validation;
    # the resolved value is stamped into provenance via model_kwargs.
    # How the backbone maps t before its sinusoid (#2315). The default keeps
    # the codes existing checkpoints were trained on; validated at build.
    from spectramr.models.blocks.timestep_embedding import validate_timestep_scale
    from spectramr.models.diffusion.kspace_process import (
        VALID_REVERSE_MODES,
    )

    self._timestep_embedding_scale = validate_timestep_scale(
        str(kwargs.get("timestep_embedding_scale", _DEFAULT_T_SCALE))
    )
    # These two embed the raw step index with a private sinusoid and never read the scale, so a
    # declared non-integer scale would be stamped on a checkpoint the model never used.
    _declared_scale = kwargs.get("timestep_embedding_scale")
    _backbone_kind = kwargs.get("backbone_type", DEFAULT_BACKBONE_TYPE)  # set by validate_head
    if (
        _backbone_kind in _RAW_STEP_BACKBONES
        and _declared_scale is not None
        and self._timestep_embedding_scale != "integer"
    ):
        raise ConfigurationError(
            f"backbone_type={_backbone_kind!r} embeds the raw integer step and ignores "
            f"timestep_embedding_scale={_declared_scale!r}. Declare 'integer' (what it "
            "computes) or use complex_unet, which honours the scale."
        )
    # A checkpoint's time_mlp is fitted to one scale; the marker travels in
    # the state dict so the hook below refuses a load under any other.
    self.register_buffer(_T_SCALE_MARKER_PREFIX + self._timestep_embedding_scale, torch.ones(1))
    self.register_load_state_dict_pre_hook(self._refuse_mismatched_timestep_scale)
    # Version 2 changed the k-space block conditioning and widened every
    # backbone input; the stamp lets a version-1 checkpoint fail by name.
    self.register_buffer(
        KSPACE_GENERATOR_ARCH_VERSION_KEY,
        torch.tensor(KSPACE_GENERATOR_ARCH_VERSION, dtype=torch.long),
    )
    self.register_load_state_dict_pre_hook(self._refuse_other_arch_version)
    watch_geometry_rule(self)
    stamp_legacy_markers(self, kwargs.pop(LEGACY_MARKERS_KNOB, None), _backbone_kind)
    stamp_horizon(
        self,
        self.num_timesteps,
        kwargs.pop(LEGACY_TIMESTEPS_KNOB, None),
        kwargs.pop(CROSS_HORIZON_KNOB, None),
    )
    return VALID_REVERSE_MODES
