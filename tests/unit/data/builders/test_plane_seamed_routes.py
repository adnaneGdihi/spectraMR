"""The ``m4raw_triplet``, ``bart_kspace`` and ``ismrmrd_kspace`` routes of
``DatasetInstantiator.create_datasets`` build plane classes on synthetic files, and the director's
plane entry serves a bart and a vf_35 ISMRMRD arm. The values are each plane dataset's parity test
(``tests/unit/data/plane/datasets/``)."""

from __future__ import annotations

from collections.abc import Sized
from pathlib import Path
from typing import cast

import numpy as np
import pytest

pytest.importorskip("spectramr_io")

from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.plane_spec.errors import PlaneRefused
from tests.unit.data.plane_spec._settings import make_settings


def _assert_builds_plane_datasets(data_config) -> None:
    built = DatasetInstantiator.create_datasets(
        data_config, [], [], None, None, seed_plan=SeedPlan(master=0)
    )
    for ds in built:
        assert ds is not None
        assert type(ds).__module__.startswith("spectramr.data.plane.datasets.")
        assert len(cast(Sized, ds)) > 0
        assert ds[0]

def _triplet_settings(tmp_path: Path, **block):
    from tests.unit.data.datasets.test_m4raw_triplet_dataset import _tree

    t2, flair = _tree(tmp_path)
    roots = {"t2_registered_root": str(t2), "flair_registered_root": str(flair)}
    return make_settings(
        data__dataset_type="m4raw_triplet",
        data__target_mode="phase_aligned_mean",
        data__m4raw_triplet={**roots, "train_split": "split", "val_split": "split", **block},
    )


def test_m4raw_triplet_route_builds_the_plane_triplet(tmp_path):
    _assert_builds_plane_datasets(_triplet_settings(tmp_path).data)


def _write_cfl(directory: Path, name: str, shape: tuple[int, ...], seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    (directory / f"{name}.hdr").write_text("# Dimensions\n" + " ".join(map(str, shape)) + "\n")
    arr.flatten(order="F").tofile(directory / f"{name}.cfl")


def _bart_settings(tmp_path: Path):
    for i in range(4):
        _write_cfl(tmp_path, f"k{i}", (8, 6, 1, 3), i)
    return make_settings(
        data__dataset_type="bart_kspace",
        data__source={"root": str(tmp_path)},
        data__split={"validation_fraction": 0.5},
        data__sampling={"patch_size": [8, 6, 1]},
        data__bart={
            "enabled": True,
            "bart_dim_map": {"coil": 3, "readout": 0, "phase": 1},
            "sampling": "cartesian",
        },
    )


def test_bart_kspace_route_builds_the_plane_bart_dataset(tmp_path):
    _assert_builds_plane_datasets(_bart_settings(tmp_path).data)


def _first_val_batch(settings):
    from spectramr.core import seeding
    from spectramr.core.seeding import SeedPlan
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    installed, seeding._ACTIVE = seeding._ACTIVE, SeedPlan.for_data(settings)
    try:
        _, val = DataPipelineDirector(settings).build_dataloaders(num_workers=0, val_only=True)
        return type(val.dataset), next(iter(val))
    finally:
        seeding._ACTIVE = installed


def test_the_director_entry_serves_a_bart_arm_from_the_plane_dataset(tmp_path):
    dataset_cls, batch = _first_val_batch(_bart_settings(tmp_path))
    assert dataset_cls.__module__ == "spectramr.data.plane.datasets.bart"
    assert "kspace" in batch


def _write_ismrmrd(path: Path, seed: int, ns: int = 16, rows: int = 6) -> None:
    from spectramr_io.testing import ismrmrd as h

    heads, data, _ = h.acquisitions(
        rows=[((), 0, 0)] * rows, ns=ns, nc=3, channels=(0, 1, 3), td=3, seed=seed
    )
    heads["idx"]["slice"] = 0
    rng = np.random.default_rng(seed + 100)
    traj = [rng.uniform(-0.45, 0.45, (ns, 3)).astype(np.float32) for _ in range(rows)]
    h.write(path, heads, data, traj, xml=h.XML)


def test_ismrmrd_kspace_route_builds_the_plane_ismrmrd_dataset(tmp_path):
    for i in range(4):
        _write_ismrmrd(tmp_path / f"m{i}.h5", seed=i)
    settings = make_settings(
        data__dataset_type="ismrmrd_kspace",
        data__source={"root": str(tmp_path)},
        data__split={"validation_fraction": 0.5},
        data__ismrmrd={"enabled": True, "density_compensation": "none"},
    )
    _assert_builds_plane_datasets(settings.data)


def test_the_vf_35_ismrmrd_options_are_served_by_the_plane(tmp_path):
    """``reconspace`` exists on the plane only (owner ruling 2026-12-09)."""
    for i in range(4):
        _write_ismrmrd(tmp_path / f"m{i}.h5", seed=i)
    block = {"enabled": True, "density_compensation": "iterative"}
    block |= {"trajectory_scale": "reconspace", "im_size": "reconspace"}
    settings = make_settings(
        data__dataset_type="ismrmrd_kspace",
        data__source={"root": str(tmp_path)},
        data__split={"validation_fraction": 0.5},
        data__ismrmrd=block,
    )
    plane_cls, batch = _first_val_batch(settings)
    assert plane_cls.__module__ == "spectramr.data.plane.datasets.ismrmrd"
    assert {"input", "target", "kspace", "trajectory"} <= set(batch)


@pytest.mark.parametrize(("dataset_type", "route"), [("mrixfields", "mrixfields"), ("image", "image_folder")])
def test_a_route_without_plane_classes_is_still_refused_by_name(dataset_type, route):
    settings = make_settings(data__dataset_type=dataset_type)
    with pytest.raises(PlaneRefused) as err:
        DatasetInstantiator.create_datasets(settings.data, [], [], None, None)
    assert (err.value.area, err.value.kind) == ("dataset", route)
