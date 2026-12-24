"""Per-arm facts and the ``PLAN.bend`` that proves a run does what its YAML declares."""

from spectramr.infrastructure.validation.plan_facts.facts import (
    ArmFacts,
    CoilBasisFact,
    DomainFact,
    LossFact,
    MetricFact,
    ModelFact,
    ScheduleFact,
    StrategyFact,
    extract_facts,
)
from spectramr.infrastructure.validation.plan_facts.plan_bend import (
    PlanVerdict,
    check_plan,
    render_plan,
)

__all__ = [
    "ArmFacts",
    "CoilBasisFact",
    "DomainFact",
    "LossFact",
    "MetricFact",
    "ModelFact",
    "PlanVerdict",
    "ScheduleFact",
    "StrategyFact",
    "check_plan",
    "extract_facts",
    "render_plan",
]
