"""The gradient files, and that a reader of them alone loads little."""

import subprocess
import sys

import pytest

from spectramr.data import gradient_files, scan_sidecars


def test_both_files(tmp_path) -> None:
    (tmp_path / "a.bval").write_text("0 1000\n2000\n")
    (tmp_path / "a.bvec").write_text("0 1 0\n0 0 1\n1 0 0\n")
    assert gradient_files.parse_bval_file(tmp_path / "a.bval") == [0.0, 1000.0, 2000.0]
    assert gradient_files.parse_bvec_file(tmp_path / "a.bvec") == [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    (tmp_path / "a.bvec").write_text("0 1\n0 0\n")
    with pytest.raises(ValueError):
        gradient_files.parse_bvec_file(tmp_path / "a.bvec")


def test_the_sidecar_module_hands_on_the_same_functions() -> None:
    assert scan_sidecars.parse_bval_file is gradient_files.parse_bval_file
    assert scan_sidecars.parse_bvec_file is gradient_files.parse_bvec_file


def test_an_analysis_starts_without_the_sidecar_readers() -> None:
    code = (
        "import sys, spectramr.infrastructure.analysis.runner; "
        "print([m for m in ('torch._dynamo', 'spectramr.data.scan_sidecars',"
        " 'spectramr.infrastructure.physics') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split("\n")[-2] == "[]", done.stdout
