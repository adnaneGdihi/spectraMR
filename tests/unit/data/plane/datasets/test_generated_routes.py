"""The plane ``synthetic`` and ``pde_synthetic`` route builders: the owner's split derivation,
records and transform, and queue metadata read without generating an item."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("spectramr_io")

from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.plane.datasets import generated_routes as gr
from spectramr.data.plane_spec.patch_plan import record_hwd


def _data(n=10, patch=(16, 1, 1), problem="burgers_1d"):
    sampling = SimpleNamespace(num_synthetic_samples=n, patch_size=list(patch))
    return SimpleNamespace(sampling=sampling, pde_problem=problem)


def test_synthetic_splits_are_the_owners():
    data = _data(n=7, patch=(6, 5, 1))
    owner = DatasetInstantiator._create_synthetic_dataset(data, None, None)
    plane = gr.synthetic_datasets(data, None, None)
    assert [d.split_records() for d in plane] == [d.split_records() for d in owner]


@pytest.mark.parametrize(
    ("problem", "patch", "hwd"),
    [("burgers_1d", (16, 1, 1), (16, 1, 1)), ("darcy_2d", (8, 8, 1), (8, 8, 1))],
)
def test_pde_records_and_extents_are_the_owners(problem, patch, hwd):
    data = _data(patch=patch, problem=problem)
    train, val = gr.pde_datasets(data, 1234, None, None)
    assert (len(train), len(val)) == (10, 1)
    assert train.split_records()[0]["file_id"] == f"{problem}_train_0"
    assert len({r["synthetic_seed"] for r in train.split_records() + val.split_records()}) == 11
    assert all(record_hwd(r) == hwd for r in train.index)
    assert [s["file_id"] for s in val.dry_iter()] == [f"{problem}_val_0"]
    item = train[0]
    assert tuple(item["input"].data.shape) == (1, *hwd)


def test_the_pde_transform_runs_on_each_item():
    seen = []

    def transform(subject):
        seen.append(subject["file_id"])
        return subject

    train, _ = gr.pde_datasets(_data(n=2), 5, transform, None)
    train[1]
    assert seen == ["burgers_1d_train_1"]
