"""Q8/G13/X9: the bench report declaration, its reader and the release gate that calls it."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from spectramr.exports.bench.report import (
    G13_FIELDS,
    REPORT_FILENAME,
    BenchReport,
    load_bench_report,
    write_bench_report,
)

pytestmark = pytest.mark.unit

_UNPROBED = {"value": None, "reason": "not probed"}
_CAPABILITIES = dict.fromkeys(("selinux_mode", "perf_event_paranoid", "rapl", "nvml", "papi", "papi_version", "num_hw_counters"), _UNPROBED) | {"papi_events": {}}  # fmt: skip
_EVENT_PLAN = {"requested": [], "passes": [], "refused": {}, "max_passes": 4, "single_run": False}
_GOOD = {
    "runtime": "ort",
    "device": "cpu",
    "engine_hash": "abc123",
    "latency_p50_ms": 1.0,
    "latency_p95_ms": 2.0,
    "latency_mean_ms": 1.2,
    "peak_memory_mb": 10.0,
    "power_mean_w": 5.0,
    "power_peak_w": 7.0,
    "power_unavailable_reason": None,
    "psnr_db_by_site": {"site_a": 40.0},
    "capabilities": _CAPABILITIES,
    "event_plan": _EVENT_PLAN,
}
_SRC = Path(__file__).resolve().parents[4] / "src" / "spectramr"


def test_the_report_carries_every_g13_field() -> None:
    assert set(G13_FIELDS) == set(_GOOD)
    assert BenchReport(**_GOOD).latency_p95_ms == 2.0


@pytest.mark.parametrize("field", sorted(_GOOD))
def test_a_report_missing_one_g13_field_is_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        BenchReport(**{k: v for k, v in _GOOD.items() if k != field})


def test_the_report_is_frozen_and_closed() -> None:
    report = BenchReport(**_GOOD)
    with pytest.raises(ValidationError):
        report.runtime = "trt"
    with pytest.raises(ValidationError):
        BenchReport(**_GOOD, extra_field=1)


def test_the_release_reader_rejects_a_file_missing_a_g13_field(tmp_path: Path) -> None:
    path = tmp_path / REPORT_FILENAME
    path.write_text(json.dumps({k: v for k, v in _GOOD.items() if k != "power_peak_w"}))
    with pytest.raises(ValidationError):
        load_bench_report(path)


def test_the_reader_round_trips_a_report_with_unavailable_power(tmp_path: Path) -> None:
    unavailable = {
        **_GOOD,
        "power_mean_w": None,
        "power_peak_w": None,
        "power_unavailable_reason": "no sensor",
    }
    path = tmp_path / REPORT_FILENAME
    path.write_text(json.dumps(unavailable))
    report = load_bench_report(path)
    assert report.power_peak_w is None
    assert write_bench_report(report, tmp_path / "again.json").exists()
    assert load_bench_report(tmp_path / "again.json") == report


def test_the_reader_does_not_soft_skip_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_bench_report(tmp_path / REPORT_FILENAME)


def test_the_release_gate_reads_bench_report_json() -> None:
    # A path constant is not a reader: the release gate declares REPORT_FILENAME among its report
    # paths, so mentioning the filename alone would pass vacuously. Only a call to the loader reads.
    readers = [
        p
        for p in _SRC.rglob("*.py")
        if "exports/bench" not in p.as_posix() and "load_bench_report(" in p.read_text()
    ]
    assert readers, (
        f"no module outside exports/bench calls load_bench_report to read {REPORT_FILENAME}"
    )


@pytest.mark.parametrize(
    "power",
    [
        {"power_mean_w": None, "power_peak_w": None},  # null with no stated reason
        {"power_unavailable_reason": "stated but power is present"},
    ],
)
def test_power_is_null_exactly_when_a_reason_is_stated(power: dict) -> None:
    with pytest.raises(ValidationError):
        BenchReport(**{**_GOOD, **power})
