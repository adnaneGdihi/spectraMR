"""Report models of the consolidation operations (SPEC-LIFECYCLE-001 C2-C4, F5)."""

from pydantic import BaseModel, ConfigDict, Field

from spectramr.infrastructure.optimization.mode_connectivity import BarrierResult
from spectramr.infrastructure.optimization.norm_statistics import NormStatReport


class RefusedIngredient(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source: int
    reason: str
    curve: tuple[float, ...] = ()  # the barrier curve that justified the refusal


class AveragingReport(BaseModel):
    """``swa``, ``soup_uniform`` and ``soup_greedy`` (``accepted``/``refused`` used by greedy)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ingredients: tuple[str, ...]
    barrier: BarrierResult | None
    norm_stats: NormStatReport
    score: float
    weight_checksum: str
    scored_by: str = "inference_forward"
    accepted: tuple[int, ...] = ()
    refused: tuple[RefusedIngredient, ...] = ()


class BarrierReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    barrier: float
    relative: float
    curve: tuple[float, ...]
    threshold: float
    refused: bool


class FisherReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    num_samples: int = Field(gt=0)
    released_part_used: str
    n_params: int = Field(ge=0)
    trace: float = Field(ge=0)
