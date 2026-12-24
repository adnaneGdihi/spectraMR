"""The runtime-shape facts: the LR schedule the run builds and the domain it outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spectramr.infrastructure.validation.plan_facts.output_domain import OutputDomainFact

__all__ = ["DomainFact", "ScheduleFact", "domain_fact", "schedule_fact"]


@dataclass(frozen=True)
class ScheduleFact:
    """The schedule record the run stamps, or why it cannot be resolved.

    ``record`` is ``resolved_schedule_record``'s answer (``{"scheduler": None}`` for a
    constant LR); on a ``ConfigurationError`` it is ``None`` and ``unresolved`` says why,
    as ``resolved_config_artifact._stamp_resolved_schedule`` records it.
    """

    record: dict[str, Any] | None
    unresolved: str | None = None
    sources: tuple[str, ...] = ("scheduler_resolution.resolved_schedule_record",)


@dataclass(frozen=True)
class DomainFact:
    """The generator's output domain, the cascade tier that decided it, and the paradigm.

    ``paradigm`` is the strategy class's own declaration (``resolve_paradigm``), as the
    step-0 trace records it; ``None`` when no class resolved or the class declares none.
    """

    output_domain: str | None
    tier: int | None
    declared: bool | None
    paradigm: str | None
    errors: tuple[tuple[str, str], ...] = ()
    sources: tuple[str, ...] = (
        "domain_inference.resolve_output_domain",
        "BaseTrainingStrategy.resolve_paradigm",
    )


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def schedule_fact(settings: Any) -> ScheduleFact:
    """The schedule fact; an unresolvable scheduler is recorded, never raised."""
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.scheduler_resolution import resolved_schedule_record

    try:
        return ScheduleFact(record=resolved_schedule_record(settings))
    except ConfigurationError as exc:
        return ScheduleFact(record=None, unresolved=str(exc))


def domain_fact(
    settings: Any, strategy_cls: type | None, output: OutputDomainFact | None = None
) -> DomainFact:
    """The domain fact, with the paradigm read off ``strategy_cls`` (not re-resolved).

    The output domain is ``output``'s decision, read once by ``output_domain_fact``.
    """
    from spectramr.infrastructure.validation.plan_facts.output_domain import output_domain_fact

    output = output or output_domain_fact(settings)
    errors = {k: v for k, v in output.errors if k == "output_domain"}
    if output.refusal is not None:
        errors["output_domain"] = f"ConfigurationError: {output.refusal}"
    paradigm = None
    if strategy_cls is None:
        errors["paradigm"] = "no strategy class resolved"
    else:
        try:
            paradigm = strategy_cls.resolve_paradigm(settings)
        except Exception as exc:
            errors["paradigm"] = _error(exc)
    return DomainFact(
        output_domain=output.domain,
        tier=output.tier,
        declared=output.declared,
        paradigm=paradigm,
        errors=tuple(sorted(errors.items())),
    )
