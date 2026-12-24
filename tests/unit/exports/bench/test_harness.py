"""Q8: rule 9b guard (green, with a planted violation) and the harness plants (strict xfail)."""

import ast
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from spectramr.core.compute_device import AcceleratorRequiredError
from spectramr.domain.exceptions import ConfigurationError
from spectramr.exports.bench.bundle import BenchBundle, write_bundle
from spectramr.exports.bench.harness import run_bench
from spectramr.exports.bench.report import G13_FIELDS
from spectramr.exports.complex_io import ExportIOContract, TensorSpec

pytestmark = pytest.mark.unit

_BENCH = Path(__file__).resolve().parents[4] / "src" / "spectramr" / "exports" / "bench"
#: ``latency.py`` selects CUDA events by device type; it still must not probe availability.
_CUDA_LITERAL_EXEMPT = {"latency.py"}


def device_probe_violations(source: str, allow_cuda_literal: bool) -> list[str]:
    """Rule 9b: no ``is_available`` call and (unless exempt) no ``"cuda"`` string literal."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr == "is_available":
            found.append(f"is_available at line {node.lineno}")
        if (
            not allow_cuda_literal
            and isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("cuda")
        ):
            found.append(f"'{node.value}' literal at line {node.lineno}")
    return found


def test_the_guard_flags_a_planted_device_probe() -> None:
    planted = 'd = "cuda" if torch.cuda.is_available() else "cpu"\n'
    assert len(device_probe_violations(planted, allow_cuda_literal=False)) == 2
    assert len(device_probe_violations(planted, allow_cuda_literal=True)) == 1


def test_no_bench_module_probes_the_device_itself() -> None:
    bad = {
        p.name: v
        for p in sorted(_BENCH.glob("*.py"))
        if (v := device_probe_violations(p.read_text(), p.name in _CUDA_LITERAL_EXEMPT))
    }
    assert bad == {}


def test_a_missing_accelerator_without_device_cpu_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("FORCE_CPU", raising=False)
    with pytest.raises(AcceleratorRequiredError):
        run_bench(BenchBundle(root=tmp_path, n_slices=1), "ort", None, "fake")


@pytest.mark.parametrize("runtime", ["no_such_runtime", "trt", "torch"])
def test_an_unsupported_runtime_raises_before_any_bundle_file_is_read(
    tmp_path: Path, runtime: str
) -> None:
    with pytest.raises(ConfigurationError, match="unsupported runtime"):
        run_bench(BenchBundle(root=tmp_path, n_slices=1), runtime, "cpu", "fake")


def test_the_whole_harness_runs_on_cpu_with_ort_and_the_fake_power_backend(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    contract = ExportIOContract(
        inputs=(TensorSpec("x", "float32", (1, 1, 8, 8)),),
        outputs=(TensorSpec("y", "float32", (1, 1, 8, 8)),),
    )
    bundle = write_bundle(
        nn.Conv2d(1, 1, 3, padding=1),
        contract,
        2,
        tmp_path,
        calibration_subjects={"sub-01"},
        slice_subjects=["sub-02", "sub-03"],
    )
    report = run_bench(bundle, "ort", "cpu", "fake")
    assert set(G13_FIELDS) == set(report.model_dump())
    assert report.engine_hash
    assert report.power_mean_w is None  # the fake backend is a test double, never a measurement
    assert report.psnr_db_by_site["unassigned"] > 60  # FP32 conv through ORT matches torch
    assert report.latency_p50_ms > 0


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte, n = n & 0x7F, n >> 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _field(num: int, payload: bytes | int) -> bytes:
    if isinstance(payload, int):
        return _varint(num << 3) + _varint(payload)
    return _varint(num << 3 | 2) + _varint(len(payload)) + payload


def _identity_onnx(shape: tuple[int, ...]) -> bytes:
    """A one-node Identity ONNX model as raw protobuf, so no ``onnx`` package is needed."""
    dims = b"".join(_field(1, _field(1, d)) for d in shape)
    info = lambda name: _field(1, name) + _field(2, _field(1, _field(1, 1) + _field(2, dims)))  # noqa: E731
    node = _field(1, b"x") + _field(2, b"y") + _field(4, b"Identity")
    graph = _field(1, node) + _field(2, b"g") + _field(11, info(b"x")) + _field(12, info(b"y"))
    return _field(1, 8) + _field(7, graph) + _field(8, _field(2, 13))


def _identity_bundle(root: Path) -> BenchBundle:
    pytest.importorskip("onnxruntime")
    bundle = BenchBundle(root=root, n_slices=2)
    bundle.model_path.write_bytes(_identity_onnx((1, 1, 4, 4)))
    x = torch.rand(2, 1, 1, 4, 4)
    torch.save(x, bundle.slices_path)
    torch.save(x, bundle.reference_path)
    bundle.sites_path.write_text(json.dumps(["unassigned", "unassigned"]))
    return bundle


def test_an_absent_power_sensor_leaves_power_null_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spectramr.exports.bench import power_rapl

    monkeypatch.setattr(power_rapl, "RAPL_ROOT", tmp_path / "no_powercap")
    report = run_bench(_identity_bundle(tmp_path), "ort", "cpu", "rapl")
    assert report.power_mean_w is None and report.power_peak_w is None
    assert "no intel-rapl zones" in report.power_unavailable_reason
    assert report.psnr_db_by_site["unassigned"] > 60  # Identity: output equals the reference


def test_a_test_double_never_fills_power_and_states_why(tmp_path: Path) -> None:
    report = run_bench(_identity_bundle(tmp_path), "ort", "cpu", "fake")
    assert report.power_mean_w is None and "test double" in report.power_unavailable_reason


def test_the_report_carries_the_probe_and_a_plan_refusing_papi_without_the_binding(
    tmp_path: Path,
) -> None:
    report = run_bench(_identity_bundle(tmp_path), "ort", "cpu", "papi", ("PAPI_TOT_INS",))
    assert report.event_plan.passes == [] and set(report.event_plan.refused) == {
        "rapl:::PACKAGE_ENERGY:PACKAGE0",
        "PAPI_TOT_INS",
    }
    assert report.capabilities.papi.value is False
    assert "PAPI plan refused" in report.power_unavailable_reason  # the gate row SKIPs with it
    assert report.power_mean_w is None


def test_conflicting_events_run_the_workload_once_per_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spectramr.exports.bench import harness

    from ._fake_papi import binding

    events = ("PAPI_TOT_INS", "PAPI_TOT_CYC")
    monkeypatch.setattr(harness, "default_binding", lambda: binding(conflicts=[events]))
    report = run_bench(_identity_bundle(tmp_path), "ort", "cpu", "fake", events)
    assert [p.events for p in report.event_plan.passes] == [[events[0]], [events[1]]]
    assert [p.measured for p in report.event_plan.passes] == [{events[0]: 7.0}, {events[1]: 7.0}]
