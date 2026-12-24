"""K-Space Undersampling Diffusion Process.

Physics-informed degradation operator that models MRI acquisition
as deterministic undersampling rather than Gaussian noise.

This implements the forward process q(x_t | x_0) = x_0 * M_t where M_t
is a sampling mask with acceleration factor R(t) that increases with t.

Reference: Bansal et al., "Cold Diffusion: Inverting Arbitrary Image Transforms"
           Applied to MRI: Degradation is undersampling, not noise.
"""

# ruff: noqa: F401  (re-exports: the package's public surface)

from __future__ import annotations

import logging

from spectramr.models.diffusion.kspace_process.accelerator_kwargs import (
    accelerator_kwargs_from_config,
    build_accelerator_kwargs,
)
from spectramr.models.diffusion.kspace_process.magnitude_ceiling import (
    DEFAULT_CLIP_REFERENCE,
    DEFAULT_REVERSE_CLIP_RATIO,
    UNCONSTRAINED_WRITER,
    VALID_CLIP_REFERENCES,
    apply_ceiling_ratio,
    band_local_magnitude_ceiling,
    clamp_to_magnitude_ceiling,
    measured_bin_bound,
    measured_write_ceiling,
)
from spectramr.models.diffusion.kspace_process.magnitude_ceiling_stats import (
    binding_stats_from_mask,
    ceiling_bind_mask,
    ceiling_binding_stats,
)
from spectramr.models.diffusion.kspace_process.modes import (
    DEFAULT_SAMPLING_STEPS,
    PROCESS_BOUND_REVERSE_MODES,
    TERMINAL_OVERWRITE_REVERSE_MODES,
    VALID_REVERSE_MODES,
    VALID_SELECTION_RULES,
    member_generator,
    resolve_sampling_steps,
    reverse_mode_defect,
    terminal_floor_defect,
    validate_sampler_determinism,
)
from spectramr.models.diffusion.kspace_process.paired import (
    paired_complex,
    paired_magnitude,
    paired_squared_magnitude,
)
from spectramr.models.diffusion.kspace_process.process import KSpaceUndersamplingProcess
from spectramr.models.diffusion.kspace_process.reverse_dispatch import reverse_loop_key
from spectramr.models.diffusion.kspace_process.reverse_noise import (
    FORWARD_NOISE_SCHEDULES,
    forward_noise_levels,
    hot_noise_increment,
    inject_reverse_step_noise,
    validate_forward_noise,
    validate_forward_noise_exclusive,
)
from spectramr.models.diffusion.kspace_process.reverse_rules import (
    step_is_inert,
    terminal_overwrite,
)
from spectramr.models.diffusion.kspace_process.sampler import PhysicsInformedColdDiffusion
from spectramr.models.diffusion.kspace_process.sampling_surfaces import (
    SAMPLING_FIELDS,
    SAMPLING_KWARG_KEYS,
    UNDECLARED_DENSITY_POWER,
    SamplingSurfaces,
    resolve_sampling_field,
    sampling_kwargs,
    undeclared_density_power,
)
from spectramr.models.diffusion.kspace_process.undersampling_resolution import (
    AXIS_CONFLICT,
    inert_density_power,
    resolve_undersampling_kwargs,
)
from spectramr.models.diffusion.reveal_plan import plan_reveals
from spectramr.models.diffusion.reverse_hooks import call_operators

logger = logging.getLogger(__name__)

__all__ = [
    "AXIS_CONFLICT",
    "DEFAULT_SAMPLING_STEPS",
    "FORWARD_NOISE_SCHEDULES",
    "PROCESS_BOUND_REVERSE_MODES",
    "SAMPLING_FIELDS",
    "SAMPLING_KWARG_KEYS",
    "UNDECLARED_DENSITY_POWER",
    "VALID_SELECTION_RULES",
    "KSpaceUndersamplingProcess",
    "PhysicsInformedColdDiffusion",
    "SamplingSurfaces",
    "forward_noise_levels",
    "hot_noise_increment",
    "inert_density_power",
    "inject_reverse_step_noise",
    "measured_write_ceiling",
    "paired_complex",
    "resolve_sampling_field",
    "resolve_sampling_steps",
    "resolve_undersampling_kwargs",
    "reverse_mode_defect",
    "sampling_kwargs",
    "terminal_floor_defect",
    "undeclared_density_power",
    "validate_forward_noise",
    "validate_forward_noise_exclusive",
    "validate_sampler_determinism",
]
