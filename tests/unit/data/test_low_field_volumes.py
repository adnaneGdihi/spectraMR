"""Files in, simulated 64 mT training pairs out."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from spectramr.data.encodings import write_nifti
from spectramr.data.index.manifest_v1 import read_v1
from spectramr.data.low_field_volumes import (
    MANIFEST,
    Person,
    head_grid,
    read_person,
    write_low_field_pairs,
)
from spectramr.data.reference_volume import load_reference_volume
from spectramr.infrastructure.physics.low_field.convert import LowFieldOptions
from spectramr.infrastructure.physics.low_field.protocols import low_field_protocol

PROTOCOL = replace(low_field_protocol("hyperfine_rc8_axial"), shape=(10, 30, 28))
CPU = torch.device("cpu")


def _person(folder: Path, name: str, split: str = "train", shift: float = 0.0) -> Person:
    """A 40 mm cube of white matter with a ventricle, 2 mm voxels, off the world's origin."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = (10.0, -40.0, 25.0)
    labels = torch.zeros(40, 40, 40)
    labels[10:30, 10:30, 10:30] = 2
    labels[18:22, 18:22, 18:22] = 4
    paths = []
    for key, image in (("t1w", labels * 10), ("t2w", labels + 5), ("labels", labels)):
        path = folder / f"{name}_{key}.nii"
        where = affine.copy()
        if key == "t2w":
            where[0, 3] += shift
        write_nifti(image[None], where, path)
        paths.append(path)
    return Person(name, *paths, split)


def _write(people, out, **kinds):
    kinds = cast(dict[str, Any], {"options": LowFieldOptions(), "seed": 1, "device": CPU} | kinds)
    return write_low_field_pairs(people, PROTOCOL, kinds.pop("contrasts", ["T1w"]), out, **kinds)


def test_the_grid_is_centred_on_the_brain(tmp_path):
    inputs = read_person(_person(tmp_path, "a"), CPU)
    middle = (torch.tensor(PROTOCOL.shape, dtype=torch.float64) - 1) / 2
    affine = head_grid(inputs, PROTOCOL)
    centre = affine[:3, :3] @ middle + affine[:3, 3]
    assert torch.allclose(centre, torch.tensor([49.0, -1.0, 64.0], dtype=torch.float64))


def test_pairs_manifest_and_provenance_agree(tmp_path):
    people = [_person(tmp_path, "a"), _person(tmp_path, "b", "val")]
    manifest = _write(people, tmp_path / "out", draws=2)
    assert manifest.name == MANIFEST
    records = read_v1(manifest, knob="data.source.paired_manifest_path").records
    assert [(r["subject_id"], r["split_hint"]) for r in records] == [
        ("a", "train"), ("a", "train"), ("b", "val"), ("b", "val"),
    ]  # fmt: skip
    record = json.loads((tmp_path / "out" / "provenance.json").read_text())
    assert record["status"] == "SIMULATED" and record["device"] == "cpu"
    stems = [Path(r["primary_path"]).name.removesuffix(".nii.gz") for r in records]
    assert sorted(record["volumes"]) == sorted(stems)
    assert len({v["seed"] for v in record["volumes"].values()}) == 4
    first, second = (load_reference_volume(r["primary_path"])["data"] for r in records[:2])
    assert tuple(first.shape) == PROTOCOL.shape
    assert not torch.equal(first, second)


def test_a_seed_gives_the_same_volume_whoever_else_is_converted(tmp_path):
    a, b = _person(tmp_path, "a"), _person(tmp_path, "b")
    _write([a, b], tmp_path / "two")
    _write([b], tmp_path / "one")
    volumes = [
        load_reference_volume(tmp_path / d / "lq" / "b_T1w_00.nii.gz") for d in ("two", "one")
    ]
    assert torch.equal(volumes[0]["data"], volumes[1]["data"])


def test_what_cannot_be_right_raises(tmp_path):
    a = _person(tmp_path, "a")
    with pytest.raises(ValueError, match="share a name"):
        _write([a, a], tmp_path / "x")
    with pytest.raises(ValueError, match="nothing random"):
        _write(
            [a],
            tmp_path / "x",
            draws=2,
            options=LowFieldOptions(noise_scale=0.0, displacement="none"),
        )
    with pytest.raises(ValueError, match="FLAIR"):
        _write([a], tmp_path / "x", contrasts=["FLAIR"])
    with pytest.raises(ValueError, match="one grid"):
        read_person(_person(tmp_path, "c", shift=4.0), CPU)
    with pytest.raises(ValueError, match="split"):
        _person(tmp_path, "d", "held-out")


class _Step:
    provides = ("contrast",)

    def __init__(self, people=()):
        self.people = people

    def refuse_people(self, people, *, use):
        if set(people) & set(self.people):
            raise ValueError(f"trained on someone {use}")

    def refuse_use(self, *, contrast, protocol):
        self.use = (contrast, protocol)

    def __call__(self, volume, *, seed, brain):
        return volume

    def stamp(self):
        return {"step": "same", "status": "SIMULATED"}


def test_a_learned_step_runs_is_stamped_and_refuses_its_people(tmp_path):
    a = _person(tmp_path, "a")
    _write([a], tmp_path / "out", learned={"T1w": _Step()})
    record = json.loads((tmp_path / "out" / "provenance.json").read_text())
    assert record["volumes"]["a_T1w_00"]["converter"]["step"] == "same"
    with pytest.raises(ValueError, match="trained on someone"):
        _write([a], tmp_path / "x", learned={"T1w": _Step(["a"])})
    with pytest.raises(ValueError, match="converter steps for"):
        _write([a], tmp_path / "x", learned={"T2w": _Step()})
