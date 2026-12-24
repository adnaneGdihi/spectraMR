"""``spectramr bench`` is on the parser and writes the one bench_report.json the gate reads."""

from pathlib import Path

import pytest
from torch import nn

from spectramr.application.release_gate import bench_row
from spectramr.cli.app import build_parser, main
from spectramr.exports.bench.bundle import write_bundle
from spectramr.exports.bench.report import load_bench_report
from spectramr.exports.complex_io import ExportIOContract, TensorSpec

pytestmark = pytest.mark.unit


def test_bench_is_on_the_parser() -> None:
    args = build_parser().parse_args(["bench", "--bundle", "b"])
    assert args.command == "bench" and args.runtime == "ort" and args.out is None


def test_the_verb_runs_a_tiny_cpu_bundle_and_the_gate_row_reads_the_report(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    contract = ExportIOContract(
        inputs=(TensorSpec("x", "float32", (1, 1, 8, 8)),),
        outputs=(TensorSpec("y", "float32", (1, 1, 8, 8)),),
    )
    write_bundle(
        nn.Conv2d(1, 1, 3, padding=1), contract, 2, tmp_path / "b",
        calibration_subjects={"a"}, slice_subjects=["b", "c"],
    )  # fmt: skip
    out = tmp_path / "bench_report.json"
    argv = ["bench", "--bundle", str(tmp_path / "b"), "--device", "cpu", "--power", "fake"]
    assert main([*argv, "--out", str(out)]) == 0
    assert load_bench_report(out).runtime == "ort"
    assert bench_row(tmp_path).status.value == "skip"  # fake power: null, stated
