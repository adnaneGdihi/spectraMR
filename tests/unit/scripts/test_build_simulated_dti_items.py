"""The simulated tensor items: the references are the tensors', and the record says SIMULATED."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from spectramr.data.index.solver_items_index import build_solver_items_index

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "data" / "build_simulated_dti_items.py"
SPEC = importlib.util.spec_from_file_location("build_simulated_dti_items", SCRIPT)
build = importlib.util.module_from_spec(SPEC)  # ty: ignore[invalid-argument-type]
SPEC.loader.exec_module(build)  # ty: ignore[missing-union-attribute]


def test_the_directions_are_unit_and_the_tensors_have_the_stated_eigenvalues() -> None:
    assert np.allclose(np.linalg.norm(build.gradient_directions(30), axis=1), 1)
    tensors, region = build.tensor_field(0.4)
    fibre = np.linalg.eigvalsh(tensors[build.SIZE // 2, 4])
    assert np.allclose(fibre, [0.3e-3, 0.4e-3, 1.7e-3])
    assert region.any() and not region.all()


def test_a_build_is_repeatable_and_every_item_is_marked(tmp_path) -> None:
    data = []
    for run in ("a", "b"):
        argv = ["--out", str(tmp_path / run), "--manifest", str(tmp_path / f"{run}.json")]
        build.main([*argv, "--items", "2"])
        records = build_solver_items_index(tmp_path / f"{run}.json")
        assert len(records) == 2 and all(r["solver_item"].simulated for r in records)
        data.append(np.load(records[1]["primary_path"]))
    assert np.array_equal(*data)
