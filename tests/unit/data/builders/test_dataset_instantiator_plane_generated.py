"""The synthetic, PDE, flow, oracle-bSSFP and npy-slice routes on the dataset class seam: from
``create_datasets`` each builds its plane dataset (item values are pinned by the tests under
``tests/unit/data/plane/``), and the director's plane entry serves the synthetic route end to
end."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spectramr_io")

from spectramr.core.seeding import SeedPlan, install_plan
from spectramr.data.builders import dataset_instantiator as di
from spectramr.data.plane import datasets as plane_datasets
from spectramr.data.plane.datasets.generated_routes import PdeSplitDataset
from spectramr.data.plane.datasets.synthetic import SyntheticDataset
from spectramr.data.plane.draws import draw_scope
from tests.unit.data.plane.datasets.test_universal_nifti import _nii
from tests.unit.data.plane_spec._settings import make_settings

GENERATED = {
    "synthetic": (
        SyntheticDataset,
        {"data__sampling__num_synthetic_samples": 5, "data__sampling__patch_size": [6, 5, 1]},
    ),
    "pde_synthetic": (
        PdeSplitDataset,
        {
            "data__pde_problem": "burgers_1d",
            "data__sampling__num_synthetic_samples": 10,
            "data__sampling__patch_size": [16, 1, 1],
        },
    ),
    "flow_synthetic": (
        plane_datasets.FlowSyntheticDataset,
        {
            "data__phase_contrast": {"enabled": True, "venc": 1.5},
            "data__flow_synthetic": {
                "enabled": True,
                "train_subjects": 1,
                "val_subjects": 1,
                "grid": [8, 16, 12],
                "frames": 4,
                "coils": 2,
            },
        },
    ),
}


def _build(data):
    plan = SeedPlan.from_settings(make_settings(), 0)
    return di.DatasetInstantiator.create_datasets(data, [], [], None, None, seed_plan=plan)


@pytest.mark.parametrize("route", sorted(GENERATED))
def test_a_generated_route_builds_its_plane_dataset(route):
    plane_cls, edits = GENERATED[route]
    data = make_settings(data__dataset_type=route, **edits).data
    for ds in _build(data):
        assert type(ds) is plane_cls
        assert len(ds) == len(ds.split_records()) > 0
        with draw_scope(0, pass_index=0, seed=3):
            assert ds[0]

def test_the_pde_shells_index_names_every_item_extent_without_generating_one():
    data = make_settings(data__dataset_type="pde_synthetic", **GENERATED["pde_synthetic"][1]).data
    train, _ = _build(data)
    assert [r["shape"] for r in train.index] == [[1, 1, 16, 1]] * len(train)
    assert len(train.dry_iter()) == len(train)


def _oracle_root(root):
    for n in range(5):
        _nii(root / f"stack_{n}.nii", (6, 5, 4), np.float32, None, n)
    _nii(root / "b0.nii", (6, 5), np.float32, None, 30)
    block = {"enabled": True, "stack_glob": "stack_*", "b0_map": "b0.nii"}
    return {"data__oracle_bssfp": block}


def _npy_root(root):
    g = np.random.default_rng(0)
    for n in range(6):
        np.save(root / f"sub-{n:02d}_T1_slice{n:03d}.npy", g.standard_normal((2, 6, 5)))
    return {}


@pytest.mark.parametrize(
    ("route", "plane_name", "write"),
    [
        ("oracle_bssfp", "OracleBssfpDataset", _oracle_root),
        ("npy_slice", "SliceDataset", _npy_root),
    ],
)
def test_a_file_backed_route_builds_its_plane_dataset(tmp_path, route, plane_name, write):
    edits = write(tmp_path)
    data = make_settings(data__dataset_type=route, data__source__root=str(tmp_path), **edits).data
    for ds in _build(data):
        assert type(ds) is getattr(plane_datasets, plane_name)
        assert len(ds) == len(ds.split_records()) > 0
        assert ds[0]

def test_the_director_plane_entry_serves_the_synthetic_route():
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    settings = make_settings(
        data__dataset_type="synthetic", data__loader__num_workers=0, **GENERATED["synthetic"][1]
    )
    install_plan(SeedPlan.from_settings(settings, 0))
    train, val = DataPipelineDirector(settings).build_dataloaders()
    served = getattr(train.dataset, "subjects_dataset", train.dataset)
    assert type(served) is SyntheticDataset and type(val.dataset) is SyntheticDataset
    assert next(iter(val))["input"].shape[-2:] == (6, 5)
