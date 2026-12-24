"""The run's settings for the k-space line saliency: the launch adapter and the applied caps.

:func:`kspace_line_saliency_admission` turns the config and the built strategy into the
primitive arguments of the pure launch table. :func:`applied_settings` resolves the knob's
forward-kind defaults in one place, so the recorder, ``test_metrics.json`` and the docs
read the same values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from spectramr.infrastructure.training.kspace_line_saliency_admission import (
    Admission,
    kspace_line_saliency_admissibility,
)

__all__ = [
    "KNOB",
    "SAMPLER_DEFAULTS",
    "SINGLE_DEFAULTS",
    "AppliedSettings",
    "applied_settings",
    "kspace_line_saliency_admission",
]

KNOB = "logging.diagnostics.kspace_line_saliency"
#: ``(max_slices, line_stride)`` when the knob leaves them null, per forward kind.
SINGLE_DEFAULTS = (4, 1)
SAMPLER_DEFAULTS = (2, 4)


@dataclass(frozen=True)
class AppliedSettings:
    """What the run probes: stamped into ``test_metrics.json`` beside the declared knob."""

    forward_kind: str
    max_slices: int
    line_stride: int
    chunk: int
    cascade_rung: float | None
    rung_rule: str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def applied_settings(knob: Any, config: Any, forward_kind: str) -> AppliedSettings:
    """The knob with its null defaults filled for ``forward_kind`` and the rung resolved."""
    slices, stride = SAMPLER_DEFAULTS if forward_kind == "sampler" else SINGLE_DEFAULTS
    rung, rule = None, None
    if forward_kind == "sampler":
        from spectramr.infrastructure.training.embedding_rung import pinned_rung

        rung, rule = pinned_rung(config, knob.cascade_rung, knob=f"{KNOB}.cascade_rung")
    return AppliedSettings(
        forward_kind=forward_kind,
        max_slices=knob.max_slices if knob.max_slices is not None else slices,
        line_stride=knob.line_stride if knob.line_stride is not None else stride,
        chunk=knob.chunk,
        cascade_rung=rung,
        rung_rule=rule,
    )


def _rung_on_ladder(config: Any, declared: float | None) -> bool:
    from spectramr.infrastructure.training.embedding_rung import pinned_rung

    try:
        rung, _ = pinned_rung(config, declared, knob=f"{KNOB}.cascade_rung")
    except ValueError:
        return False
    return rung is not None


def kspace_line_saliency_admission(
    config: Any, strategy: Any, *, world_size: int, sanity_check: bool, validate_only: bool
) -> Admission:
    """The launch decision for the run's settings and the built strategy."""
    from spectramr.config.schemas.model import is_kspace_cold_diffusion
    from spectramr.infrastructure.builders.directors.test_split import declares_test_set
    from spectramr.infrastructure.physics.line_axis import LINE_AXIS_DIM, line_axis_for
    from spectramr.infrastructure.training.utils.domain_inference import loader_serves_kspace
    from spectramr.models.diffusion.kspace_process import SamplingSurfaces

    data = config.data
    acquisition = getattr(data, "acquisition", None)
    axis = None if acquisition is None else acquisition.phase_encode_axis
    model_kwargs = getattr(getattr(config, "model", None), "model_kwargs", None)
    direction = SamplingSurfaces.read(
        getattr(config, "undersampling", None),
        model_kwargs if isinstance(model_kwargs, dict) else None,
    ).resolve("mask_direction")
    line_dim = None
    if direction is not None and (axis in (-1, -2) or direction in ("x", "y")):
        line_dim = LINE_AXIS_DIM[line_axis_for(direction, axis)]
    adapters = getattr(config, "adapters", None)
    validation = config.validation
    scoring = validation.scoring
    kind = str(getattr(strategy, "kspace_line_saliency_forward", "undeclared"))
    sampler = kind == "sampler"
    coils = getattr(data, "coils", None)
    knob = config.logging.diagnostics.kspace_line_saliency
    return kspace_line_saliency_admissibility(
        world_size=world_size,
        sanity_check=sanity_check,
        test_set_declared=declares_test_set(config),
        test_pass_infer=data.source.test_pass == "infer",
        validate_only=validate_only,
        forward_kind=kind,
        sampler_line_seam=sampler
        and getattr(strategy, "kspace_line_saliency_sampler_seam", False) is True
        and is_kspace_cold_diffusion(config.model.model_type),
        ensemble=sampler and int(validation.sampling.ensemble_samples) > 1,
        full_coil_reference=sampler
        and getattr(coils, "eval_keep", None) is not None
        and getattr(coils, "eval_keep_reference", None) == "full",
        cascade_rung_on_ladder=not sampler or _rung_on_ladder(config, knob.cascade_rung),
        loader_serves_kspace=loader_serves_kspace(config),
        phase_encode_axis=axis,
        mask_line_dim=line_dim,
        multislice=bool(data.multislice_enabled),
        adapters=adapters is not None
        and bool(adapters.pre_model or adapters.post_model or adapters.pre_loss_target),
        recorrupted_inference=scoring.recorrupted_inference is not None,
        coil_manifold_projection=bool(scoring.coil_manifold_projection),
        compile_=bool(config.optimization.compile.enabled),
    )
