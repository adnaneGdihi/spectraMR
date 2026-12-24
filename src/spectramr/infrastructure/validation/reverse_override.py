"""``--reverse-mode`` / ``--reverse-observed-input``: grade one checkpoint under another reverse loop.

Each flag becomes an ``--override`` of ``model.model_kwargs`` on the frozen settings. Before any
model loads, the overridden settings go through the mode checks the build runs: the generator's
kwarg validators, its process rules (t=0 schedule floor, line axis) and the score-prior
rule. The result is written to ``inference/reverse_<mode>[_<obs>]/``
(:func:`spectramr.core.run_artifacts.reverse_subdir`), so two modes never share a directory.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.overrides import apply_overrides
from spectramr.config.settings import TrainingSettings
from spectramr.core.run_artifacts import (
    OBSERVED_INPUT_OVERRIDE_KEY,
    REVERSE_MODE_OVERRIDE_KEY,
)
from spectramr.domain.exceptions import ConfigurationError

REVERSE_MODE_FLAG = "--reverse-mode"
REVERSE_OBSERVED_INPUT_FLAG = "--reverse-observed-input"
#: The ``model_kwargs`` keys the flags set; a unit test pins them to the generator's spelling.
REVERSE_MODE_KNOB = REVERSE_MODE_OVERRIDE_KEY.rsplit(".", 1)[1]
OBSERVED_INPUT_KNOB = OBSERVED_INPUT_OVERRIDE_KEY.rsplit(".", 1)[1]
_KSPACE_MODEL_TYPE = "kspace_cold_diffusion"
#: The only samplers the generator forwards ``reverse_mode`` to (``sample()``).
_REVERSE_LOOP_SAMPLERS = frozenset({"cold_mri"})


def reverse_overrides(mode: str | None, observed_input: str | None) -> list[str]:
    """The ``key=value`` overrides that carry the two flags into the settings."""
    lines = [] if mode is None else [f"{REVERSE_MODE_OVERRIDE_KEY}={mode}"]
    if observed_input is not None:
        lines.append(f"{OBSERVED_INPUT_OVERRIDE_KEY}={observed_input}")
    return lines


def _sampler_name(settings: TrainingSettings, kwargs: dict[str, Any]) -> str:
    """The sampler the generator resolves: model_kwargs, else a declared training.diffusion.sampler."""
    name = kwargs.get("sampler") or kwargs.get("inference_sampler")
    diffusion = settings.training.diffusion
    if not name and diffusion is not None and "sampler" in diffusion.model_fields_set:
        name = diffusion.sampler
    return str(name or "cold_mri")


def reverse_process_defect(settings: TrainingSettings, mode: str) -> str | None:
    """Why the forward process ``settings`` declares cannot run ``mode``, else ``None``.

    Shared by the audit and ``--reverse-mode``; the generator asks the same of its own
    process at build.
    """
    from spectramr.models.diffusion.kspace_process import (
        PROCESS_BOUND_REVERSE_MODES,
        reverse_mode_defect,
    )

    if mode not in PROCESS_BOUND_REVERSE_MODES or not getattr(settings, "undersampling", None):
        return None
    from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
        build_process_from_config,
    )

    process = build_process_from_config(settings.model_dump(mode="json"), settings)
    return None if process is None else reverse_mode_defect(mode, process)


def reverse_override_defects(
    settings: TrainingSettings, mode: str | None, observed_input: str | None
) -> list[str]:
    """Why the override cannot apply to ``settings``; empty = legal."""
    if mode is None and observed_input is None:
        return []
    if mode is None:
        return [
            f"{REVERSE_OBSERVED_INPUT_FLAG} needs {REVERSE_MODE_FLAG}: the output directory "
            "is keyed by the mode it applies to."
        ]
    # Lazy: the model packages import torch and the sampler registry.
    from spectramr.infrastructure.physics.dc_settings import (
        canonical_dc_method,
        resolve_effective_dc,
    )
    from spectramr.infrastructure.training.strategies.score_sde_config import (
        is_score_prior_arm,
        validate_score_prior_config,
    )
    from spectramr.models.diffusion.kspace_process import VALID_REVERSE_MODES
    from spectramr.models.diffusion.reverse_freeze import validate_freeze_from_acceleration
    from spectramr.models.diffusion.reverse_physics import resolve_reverse_physics_kwargs
    from spectramr.models.diffusion.reverse_refine import validate_refine_alpha

    if mode not in VALID_REVERSE_MODES:
        return [f"{REVERSE_MODE_FLAG} {mode!r} is not one of {sorted(VALID_REVERSE_MODES)}."]
    if settings.model.model_type != _KSPACE_MODEL_TYPE:
        return [
            f"{REVERSE_MODE_FLAG} sets a cold-diffusion reverse loop; model_type="
            f"{settings.model.model_type!r} runs none."
        ]
    candidate = apply_overrides(settings, reverse_overrides(mode, observed_input))
    kwargs = dict(candidate.model.model_kwargs or {})
    sampler = _sampler_name(candidate, kwargs)
    if sampler.lower() not in _REVERSE_LOOP_SAMPLERS:
        return [
            f"{REVERSE_MODE_FLAG} is read only by the cold_mri sampler; this arm samples with "
            f"{sampler!r}, which would run its own loop under a stamp naming {mode!r}."
        ]
    # The generator's dc_method after generator_kwargs injects physics.data_consistency.
    dc_method = canonical_dc_method(resolve_effective_dc(candidate).method)
    try:
        validate_refine_alpha(mode, kwargs.get("reverse_refine_alpha"))
        validate_freeze_from_acceleration(mode, kwargs.get("reverse_freeze_from_acceleration"))
        resolve_reverse_physics_kwargs(mode, dc_method, kwargs)
        if is_score_prior_arm(candidate):
            validate_score_prior_config(candidate)
    except (ValueError, ConfigurationError) as exc:
        return [str(exc)]
    defect = reverse_process_defect(candidate, mode)
    return [] if defect is None else [defect]


def with_reverse_override(
    settings: TrainingSettings, mode: str | None, observed_input: str | None
) -> TrainingSettings:
    """``settings`` running the overridden reverse loop; raises when the arm cannot run it."""
    if mode is None and observed_input is None:
        return settings
    defects = reverse_override_defects(settings, mode, observed_input)
    if defects:
        raise ConfigurationError(defects[0])
    return apply_overrides(settings, reverse_overrides(mode, observed_input))


def reverse_source(mode: str | None, observed_input: str | None) -> dict[str, str]:
    """The inference ``source`` entries the flags stamp (none when neither is set)."""
    out: dict[str, str] = {}
    if mode is not None:
        out[REVERSE_MODE_KNOB] = mode
    if observed_input is not None:
        out[OBSERVED_INPUT_KNOB] = observed_input
    return out


__all__ = [
    "OBSERVED_INPUT_KNOB",
    "REVERSE_MODE_FLAG",
    "REVERSE_MODE_KNOB",
    "REVERSE_OBSERVED_INPUT_FLAG",
    "reverse_override_defects",
    "reverse_overrides",
    "reverse_source",
    "with_reverse_override",
]
