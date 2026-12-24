"""The bench report: the artifact the release gate reads (SPEC-LIFECYCLE-001 Q8, X9, G13).

Cost class: host-side, once per run. ``power_*`` is ``None`` when no sensor was read, and
``power_unavailable_reason`` then says why (and is ``None`` otherwise): never a made-up number.
``capabilities`` (what the host can count) and ``event_plan`` (which counters ran in which pass,
which were refused and why) are required G13 fields, probed and planned before sampling.
"""

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from spectramr.exports.bench.capability import CapabilityProbe
from spectramr.exports.bench.event_plan import EventPlan

REPORT_FILENAME = "bench_report.json"


class BenchReport(BaseModel):
    """Every G13 field; a report missing one is rejected, never completed with a default."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    runtime: str
    device: str
    engine_hash: str
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float
    peak_memory_mb: float
    power_mean_w: float | None
    power_peak_w: float | None
    psnr_db_by_site: dict[str, float]
    power_unavailable_reason: str | None
    capabilities: CapabilityProbe
    event_plan: EventPlan

    @model_validator(mode="after")
    def _power_null_iff_reason_stated(self) -> Self:
        null = self.power_mean_w is None or self.power_peak_w is None
        if null != bool(self.power_unavailable_reason):
            raise ValueError(
                "power_unavailable_reason is stated exactly when a power field is null"
            )
        return self


G13_FIELDS: tuple[str, ...] = tuple(BenchReport.model_fields)


def load_bench_report(path: str | Path) -> BenchReport:
    """Read ``bench_report.json`` as the release gate does; reject a missing G13 field.

    SPEC-LIFECYCLE-001 Q8. Cost class: host-side, once per release; reads one small JSON file.

    Raises:
        FileNotFoundError: ``path`` does not exist (a missing report is never soft-skipped).
        pydantic.ValidationError: A G13 field is absent or an unknown field is present.
    """
    return BenchReport.model_validate_json(Path(path).read_text())


def write_bench_report(report: BenchReport, path: str | Path) -> Path:
    """Write ``report`` as JSON to ``path`` (the file :func:`load_bench_report` reads)."""
    out = Path(path)
    out.write_text(report.model_dump_json(indent=2))
    return out
