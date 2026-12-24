"""The ``strategies.diffusion`` package keeps its public names and exports no dependency."""

from __future__ import annotations

import ast
import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest

import spectramr.infrastructure.training.strategies.diffusion as diffusion

_PKG = Path(diffusion.__file__).parent


@pytest.mark.parametrize("name", diffusion.__all__)
def test_every_exported_name_is_the_object_its_defining_module_holds(name: str) -> None:
    obj = getattr(diffusion, name)
    owner = importlib.import_module(obj.__module__)
    assert getattr(owner, name) is obj


@pytest.mark.parametrize(
    "name", ["torch", "rung_for_acceleration", "estimate_smaps_calibrated", "weights"]
)
def test_a_dependency_is_not_a_patch_target_on_the_package(name: str) -> None:
    assert not hasattr(diffusion, name)


def test_no_relative_import_reaches_outside_the_package() -> None:
    offenders = []
    for path in sorted(_PKG.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level:
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, offenders


def test_the_dotted_class_paths_resolve_in_a_cold_process() -> None:
    code = (
        "import spectramr.infrastructure.training.strategies.diffusion as d;"
        "print(d.DiffusionTrainingStrategy.__qualname__, d.XDiffusionTrainingStrategy.__qualname__)"
    )
    env = {**os.environ, "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.split() == ["DiffusionTrainingStrategy", "XDiffusionTrainingStrategy"]


def test_class_body_keeps_the_defs_the_ownership_probes_read() -> None:
    cls = diffusion.DiffusionTrainingStrategy
    hooks = {
        "validation_step",
        "train_step",
        "_compute_losses_impl",
        "_generate_validation_prediction",
    }
    assert hooks <= vars(cls).keys()
    for name in ("_compute_losses_impl", "validation_step", "_generate_validation_prediction"):
        assert getattr(cls, name).__qualname__ == f"DiffusionTrainingStrategy.{name}"


def test_facts_bound_into_the_class_body_read_the_real_source() -> None:
    cls = diffusion.DiffusionTrainingStrategy
    assert "validation_emits_rung_keys_only" in vars(cls)
    assert "config.undersampling is not None" in inspect.getsource(
        cls.validation_emits_rung_keys_only
    )
