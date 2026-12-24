"""The ``pipelines/training`` package: its public surface and the imports its modules may use."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import spectramr

PACKAGE = Path(spectramr.__file__).resolve().parent / "pipelines" / "training"


def test_the_package_exports_exactly_the_two_public_names():
    import spectramr.pipelines.training as training

    assert training.__all__ == ("TrainingLoop", "run_training_pipeline")
    assert callable(training.run_training_pipeline)
    assert isinstance(training.TrainingLoop, type)


def test_any_other_name_raises_rather_than_resolving(monkeypatch):
    import spectramr.pipelines.training as training

    with pytest.raises(AttributeError):
        monkeypatch.setattr(training, "_run_validation", lambda: None, raising=True)


def test_importing_the_package_sets_the_cublas_workspace_before_any_submodule():
    code = (
        "import os; os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None);"
        "import spectramr.pipelines.training;"
        "print(os.environ['CUBLAS_WORKSPACE_CONFIG'])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().endswith(":4096:8")


def _relative_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        f"{path.name}:{n.lineno}"
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.level > 1
    ]


def test_no_module_of_the_package_reaches_outside_it_with_a_relative_import():
    """A relative import moved verbatim into a sub-package resolves to the wrong package, and
    does so only when its function runs. A one-dot import names a sibling; deeper ones do not."""
    bad = [r for p in sorted(PACKAGE.rglob("*.py")) for r in _relative_imports(p)]
    assert bad == []


def test_the_relative_import_check_can_fail(tmp_path):
    plant = tmp_path / "planted.py"
    plant.write_text("def f():\n    from ..x import y\n    return y\n")
    assert _relative_imports(plant) == ["planted.py:2"]
