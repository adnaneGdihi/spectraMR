"""The DC fact: what ``dc_layer_plan`` decides from, for a k-space cold-diffusion arm, and its answer.

Read from one ``resolve_generator_kwargs`` call (the kwargs the generator is built with),
through ``resolve_effective_dc`` and ``dc_plan_from_kwargs``, the composition the
generator calls. Any other model type has no DC fact (``None``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

__all__ = ["DCFact", "dc_fact"]


@dataclass(frozen=True)
class DCFact:
    """The inputs of ``verification/bend/construct/dc_selection`` and the plan Python returned.

    ``declared`` is the ``dc_method`` on the resolved kwargs (``None`` when absent there);
    ``refusal`` is ``"<Type>: message"`` when the plan raised. ``errors`` holds why the
    kwargs could not be resolved; the other fields are then unset.
    """

    use_dc: bool | None = None
    declared: str | None = None
    has_declaration: bool = False
    disabled_spelling: bool = False
    default: str | None = None
    backbone_owns_dc: bool | None = None
    log_scaled: bool | None = None
    guard_radius_declared: bool = False
    target_channels_known: bool = True
    sigma_source: str | None = None
    wiener_learnable_beta: object = None
    off_grid: bool = False
    plan: tuple[str | None, str | None, bool] | None = None
    refusal: str | None = None
    errors: tuple[tuple[str, str], ...] = ()
    sources: tuple[str, ...] = (
        "generator_kwargs.resolve_generator_kwargs",
        "dc_settings.resolve_effective_dc",
        "dc_plan.dc_plan_from_kwargs",
        "forward_process_registry.FORWARD_PROCESS_REGISTRY[...].degrades_off_grid",
        "KSpaceColdDiffusionGenerator._IMAGE_DOMAIN_DC_BACKBONES",
    )


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def dc_fact(settings: Any) -> DCFact | None:
    """The DC fact for a k-space cold-diffusion arm; ``None`` for any other model type."""
    from spectramr.config.schemas.child_node import DEFAULT_BACKBONE_TYPE, child_type
    from spectramr.config.schemas.model import is_kspace_cold_diffusion
    from spectramr.config.schemas.physics import DEFAULT_DC_METHOD, DEFAULT_DC_NOISE_SIGMA_SOURCE
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
    from spectramr.infrastructure.physics.dc_plan import dc_plan_from_kwargs
    from spectramr.infrastructure.physics.dc_settings import is_disabled_dc_method
    from spectramr.models.diffusion.forward_process_registry import (
        DEFAULT_PROCESS_TYPE,
        FORWARD_PROCESS_REGISTRY,
        list_forward_processes,
    )
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    if not is_kspace_cold_diffusion(getattr(getattr(settings, "model", None), "model_type", None)):
        return None
    try:
        kw = resolve_generator_kwargs(settings, model_cls=KSpaceColdDiffusionGenerator)
    except Exception as exc:  # recorded; the build raises it itself
        return DCFact(errors=(("kwargs", _error(exc)),))
    backbone = child_type(kw, "backbone", DEFAULT_BACKBONE_TYPE)
    owns = backbone in KSpaceColdDiffusionGenerator._IMAGE_DOMAIN_DC_BACKBONES
    log = kw.get("kspace_log_scaled")
    process_type = child_type(kw, "process", DEFAULT_PROCESS_TYPE)
    if process_type not in list_forward_processes():
        return DCFact(errors=(("process", f"unknown process type {process_type!r}"),))
    # The generator reads ``degrades_off_grid`` off the process it builds (a class attribute).
    off_grid = getattr(FORWARD_PROCESS_REGISTRY[process_type], "degrades_off_grid", False) is True
    fact = DCFact(
        use_dc=bool(kw.get("use_dc", True)),
        declared=None if kw.get("dc_method") is None else str(kw["dc_method"]),
        has_declaration="dc_method" in kw,
        disabled_spelling="dc_method" in kw and is_disabled_dc_method(kw["dc_method"]),
        default=DEFAULT_DC_METHOD,
        backbone_owns_dc=owns,
        log_scaled=log,
        guard_radius_declared=kw.get("dc_guard_radius") is not None,
        sigma_source=str(kw.get("dc_noise_sigma_source", DEFAULT_DC_NOISE_SIGMA_SOURCE)),
        wiener_learnable_beta=kw.get("wiener_learnable_beta"),
        off_grid=off_grid,
    )
    try:
        p = dc_plan_from_kwargs(
            kw,
            backbone_owns_dc=owns,
            log_scaled=log,
            target_channels_known=True,
            backbone_type=backbone,
            off_grid=off_grid,
        )
    except Exception as exc:  # a refusal is the plan's answer, recorded as such
        return replace(fact, refusal=_error(exc))
    return replace(fact, plan=(p.layer, p.basis, p.backbone_owned))
