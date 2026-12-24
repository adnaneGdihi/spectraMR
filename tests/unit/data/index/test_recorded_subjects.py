"""``RecordedSubjectsDataset``: the generator and residual routes name their records (I10)."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.enums import SplitRole
import spectramr.data.plane as plane
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.index.recorded_subjects import (
    RecordedSubjectsDataset,
    subject_file_records,
    synthetic_records,
)
from spectramr.data.splits.split_guard import SplitLeakError, guard_loader_split, split_records_of

pytestmark = pytest.mark.unit


def _subject(file_id: str) -> plane.Subject:
    return plane.Subject(input=plane.ScalarImage(tensor=torch.zeros(1, 2, 2, 1)), file_id=file_id)


def test_one_record_per_subject_is_required() -> None:
    with pytest.raises(ValueError, match="2 split records for 1 subjects"):
        RecordedSubjectsDataset(
            plane.SubjectsDataset([_subject("a")]), synthetic_records([0, 1], "synthetic")
        )


def test_records_are_served_in_order_as_copies_and_the_dataset_pickles() -> None:
    ds = RecordedSubjectsDataset(
        plane.SubjectsDataset([_subject("a"), _subject("b")]), synthetic_records([3, 4], "x")
    )
    records = split_records_of(ds, "synthetic")
    assert records == [
        {"synthetic_seed": 3, "file_id": "x_seed3"},
        {"synthetic_seed": 4, "file_id": "x_seed4"},
    ]
    records[0]["synthetic_seed"] = 99
    assert ds.split_records()[0]["synthetic_seed"] == 3
    assert pickle.loads(pickle.dumps(ds)).split_records() == ds.split_records()
    assert len(ds) == 2 and isinstance(ds[0], plane.Subject)


def test_a_file_backed_subject_records_its_path_else_its_file_id(tmp_path) -> None:
    on_disk = tmp_path / "sub-04_T1w.nii.gz"
    plane.ScalarImage(tensor=torch.zeros(1, 2, 2, 1)).save(on_disk)
    loaded = plane.Subject(input=plane.ScalarImage(on_disk), file_id="sub-04_T1w")
    assert subject_file_records([loaded, _subject("vol_7")]) == [
        {"path": str(on_disk), "file_id": "sub-04_T1w"},  # file_id kept beside the path (2026-11-29)
        {"file_id": "vol_7"},
    ]


def _synthetic_config(num_samples: int):
    return SimpleNamespace(
        sampling=SimpleNamespace(num_synthetic_samples=num_samples, patch_size=[4, 4, 1])
    )


def test_the_synthetic_route_names_disjoint_seeds() -> None:
    train, val = DatasetInstantiator._create_synthetic_dataset(_synthetic_config(10), None, None)
    hashes = guard_loader_split(SplitRole.TRAINING, train.split_records(), val.split_records(), dataset="d")
    assert (hashes["train"]["n_identities"], hashes["val"]["n_identities"]) == (9, 1)
    assert hashes["val"]["identity_source"] == "synthetic"


def test_planted_one_synthetic_sample_serves_its_training_sample_as_validation() -> None:
    """``val = train[split_idx:] or train[:1]``: with one sample val IS train, now refused."""
    train, val = DatasetInstantiator._create_synthetic_dataset(_synthetic_config(1), None, None)
    with pytest.raises(SplitLeakError, match="synthetic-0"):
        guard_loader_split(SplitRole.TRAINING, train.split_records(), val.split_records(), dataset="d")


def _pde_config(problem: str = "burgers_1d") -> SimpleNamespace:
    return SimpleNamespace(
        pde_problem=problem,
        sampling=SimpleNamespace(num_synthetic_samples=3, patch_size=[16, 1, 1]),
    )


def test_the_pde_route_records_the_seeds_it_drew(monkeypatch) -> None:
    from spectramr.core.seeding import SeedPlan
    from spectramr.data.index.pde_seed import pde_sample_seed

    plan = SeedPlan(master=7, split=5)
    monkeypatch.setattr(DatasetInstantiator, "_seed_plan", plan, raising=False)
    train, val = DatasetInstantiator._create_pde_synthetic_dataset(_pde_config(), None, None)
    for ds, split, n in ((train, "train", 3), (val, "val", 1)):
        want = [
            {
                "synthetic_seed": pde_sample_seed(5, "burgers_1d", split, i),
                "file_id": f"burgers_1d_{split}_{i}",
            }
            for i in range(n)
        ]
        assert ds.split_records() == want
        assert [ds[i]["file_id"] for i in range(n)] == [r["file_id"] for r in want]
    guard_loader_split(SplitRole.TRAINING, train.split_records(), val.split_records(), dataset="d")


def test_the_pde_route_follows_the_split_seed_not_the_run_seed_and_needs_a_plan(
    monkeypatch,
) -> None:
    from spectramr.core.seeding import SeedPlan

    def first_input(master, split):
        plan = SeedPlan(master=master, split=split)
        monkeypatch.setattr(DatasetInstantiator, "_seed_plan", plan, raising=False)
        return DatasetInstantiator._create_pde_synthetic_dataset(_pde_config(), None, None)[0][0]

    assert torch.equal(first_input(5, 42)["input"].data, first_input(6, 42)["input"].data)
    assert not torch.equal(first_input(5, 42)["input"].data, first_input(5, 43)["input"].data)
    monkeypatch.setattr(DatasetInstantiator, "_seed_plan", None, raising=False)
    with pytest.raises(ValueError, match="pde_synthetic route draws a seeded stream"):
        DatasetInstantiator._create_pde_synthetic_dataset(_pde_config(), None, None)
