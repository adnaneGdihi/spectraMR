"""The facts a run's plan is proven from, read through the functions production runs.

Each fact is the input of one proven Bend decision model (``verification/bend``): the
strategy ladder, loss reachability and metric selection. The extractor never decides
what the run does; it gathers what the decision needs and records where each part
came from, so ``PLAN.bend`` can prove the decision and the fact stays auditable.
Each fact lives in its own module; this one resolves the strategy class once and
hands it to every fact that reads against it.
"""

from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass, field
from typing import Any

from spectramr.infrastructure.validation.plan_facts.attention import AttentionFact, attention_fact
from spectramr.infrastructure.validation.plan_facts.calibration import (
    CalibrationFact,
    calibration_fact,
)
from spectramr.infrastructure.validation.plan_facts.coil_basis import CoilBasisFact, coil_basis_fact
from spectramr.infrastructure.validation.plan_facts.dc import DCFact, dc_fact
from spectramr.infrastructure.validation.plan_facts.kspace_seat import SeatFact, seat_fact
from spectramr.infrastructure.validation.plan_facts.losses import LossFact, loss_fact
from spectramr.infrastructure.validation.plan_facts.metric_transform import (
    MetricTransformFact,
    metric_transform_fact,
)
from spectramr.infrastructure.validation.plan_facts.metrics import MetricFact, metric_fact
from spectramr.infrastructure.validation.plan_facts.model import ModelFact, model_fact
from spectramr.infrastructure.validation.plan_facts.model_kwargs import (
    ModelKwargsFact,
    model_kwargs_fact,
)
from spectramr.infrastructure.validation.plan_facts.output_domain import (
    OutputDomainFact,
    output_domain_fact,
)
from spectramr.infrastructure.validation.plan_facts.runtime_shape import (
    DomainFact,
    ScheduleFact,
    domain_fact,
    schedule_fact,
)
from spectramr.infrastructure.validation.plan_facts.strategy import StrategyFact, strategy_fact
from spectramr.infrastructure.validation.plan_facts.undersampling import (
    UndersamplingFact,
    undersampling_fact,
)

__all__ = [
    "ArmFacts",
    "AttentionFact",
    "CalibrationFact",
    "CoilBasisFact",
    "DomainFact",
    "LossFact",
    "MetricFact",
    "MetricTransformFact",
    "ModelFact",
    "ModelKwargsFact",
    "OutputDomainFact",
    "ScheduleFact",
    "SeatFact",
    "StrategyFact",
    "UndersamplingFact",
    "extract_facts",
]


@dataclass(frozen=True)
class ArmFacts:
    """Everything one loaded arm resolves to, each part read through its production owner.

    ``strategy``, ``losses`` and ``metrics`` feed ``PLAN.bend``; the later parts default
    to ``None`` so a hand-built ``ArmFacts`` stays valid as parts are added.
    """

    strategy: StrategyFact
    losses: LossFact
    metrics: MetricFact
    model: ModelFact | None = None
    schedule: ScheduleFact | None = None
    domain: DomainFact | None = None
    coil_basis: CoilBasisFact | None = None
    seat: SeatFact | None = None
    dc: DCFact | None = None
    notes: tuple[str, ...] = field(default=())
    undersampling: UndersamplingFact | None = None
    calibration: CalibrationFact | None = None
    output_domain: OutputDomainFact | None = None
    metric_transform: MetricTransformFact | None = None
    attention: AttentionFact | None = None
    model_kwargs: ModelKwargsFact | None = None

    def to_json(self) -> dict[str, Any]:
        """Every field as JSON-safe data: sets sorted, tuples as lists, so equal facts dump equal."""
        return _plain(self)


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return _plain(value.value)
    if isinstance(value, (set, frozenset)):
        return sorted((_plain(v) for v in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def extract_facts(settings: Any) -> ArmFacts:
    """The facts ``PLAN.bend`` proves the run's intent from, for one loaded arm."""
    strategy, cls = strategy_fact(settings)
    output = output_domain_fact(settings)
    return ArmFacts(
        strategy=strategy,
        losses=loss_fact(settings, cls),
        metrics=metric_fact(settings),
        model=model_fact(settings),
        schedule=schedule_fact(settings),
        domain=domain_fact(settings, cls, output),
        coil_basis=coil_basis_fact(settings),
        seat=seat_fact(settings),
        dc=dc_fact(settings),
        undersampling=undersampling_fact(settings),
        calibration=calibration_fact(settings),
        output_domain=output,
        metric_transform=metric_transform_fact(settings),
        attention=attention_fact(settings),
        model_kwargs=model_kwargs_fact(settings),
    )
