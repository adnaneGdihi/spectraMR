"""Real field pairs: the 3 T image lands on the scan's grid, and an unpaired set has no pair."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data.encodings import write_nifti
from spectramr.data.field_pairs import Scan, high_field_on_scan, read_scan, write_field_pairs
from spectramr.data.index.manifest_v1 import read_v1
from spectramr.data.low_field_volumes import Person, head_grid, read_person
from spectramr.data.reference_volume import load_reference_volume
from spectramr.infrastructure.physics.low_field.protocols import low_field_protocol

PROTOCOL = replace(low_field_protocol("hyperfine_rc8_axial"), shape=(10, 30, 28))
CPU = torch.device("cpu")


def _person(folder: Path, name: str, split: str = "train") -> Person:
    """White matter with an off-centre ventricle, 2 mm voxels."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = (10.0, -40.0, 25.0)
    labels = torch.zeros(40, 40, 40)
    labels[10:30, 10:30, 10:30] = 2
    labels[12:18, 20:26, 16:24] = 4
    paths = []
    for key, image in (("t1w", labels * 10), ("t2w", labels + 5), ("labels", labels)):
        paths.append(folder / f"{name}_{key}.nii")
        write_nifti(image[None], affine, paths[-1])
    return Person(name, *paths, split)


def _scan(folder: Path, person: Person) -> tuple[Scan, torch.Tensor]:
    """The person's own image on the protocol grid, stored LAS as (x, y, z)."""
    inputs = read_person(person, CPU)
    grid = head_grid(inputs, PROTOCOL)
    image = high_field_on_scan(inputs, PROTOCOL, "T1w", grid, distortion="none")
    path = folder / f"{person.name}_scan.nii"
    affine = grid[:, [2, 1, 0, 3]].numpy().copy()
    affine[:3, 3] += affine[:3, 0] * (image.shape[2] - 1)
    affine[:3, 0] *= -1
    write_nifti(image.permute(2, 1, 0).flip(0)[None].contiguous(), affine, path)
    return Scan(person.name, "T1w", path), image


def test_the_3t_image_lands_on_the_scan(tmp_path):
    a = _person(tmp_path, "a", "val")
    scan, image = _scan(tmp_path, a)
    volume, affine = read_scan(scan.path, PROTOCOL)
    assert torch.allclose(affine, head_grid(read_person(a, CPU), PROTOCOL), atol=1e-4)
    assert torch.allclose(volume, image / image.mean(), atol=1e-3)
    manifest = write_field_pairs(
        [a], [scan], PROTOCOL, tmp_path / "out", distortion="none", seed=1, device=CPU
    )
    (row,) = read_v1(manifest, knob="t").records
    assert (row["subject_id"], row["split_hint"], row["field_strength"]) == ("a", "val", 3.0)
    lq, hq = (load_reference_volume(row[k])["data"] for k in ("primary_path", "target_path"))
    assert torch.allclose(lq / lq.mean(), hq / hq.mean(), atol=1e-3)


def test_partners_break_the_pairing_and_a_pair_among_them_raises(tmp_path):
    people = [_person(tmp_path, n) for n in ("a", "b", "c")]
    scan, _ = _scan(tmp_path, people[0])

    def write(partners):
        return write_field_pairs(
            people, [scan], PROTOCOL, tmp_path / "out", distortion="none", seed=1, device=CPU,
            partners=partners,
        )  # fmt: skip

    write({"a": ["b", "c"]})
    pairs = json.loads((tmp_path / "out" / "provenance.json").read_text())["pairs"]
    assert {(p["high_field"], p["low_field"], p["paired"]) for p in pairs.values()} == {
        ("b", "a", False), ("c", "a", False),
    }  # fmt: skip
    with pytest.raises(ValueError, match="their own partners"):
        write({"a": ["b", "a"]})


def test_a_foreign_grid_or_an_unknown_distortion_raises(tmp_path):
    a = _person(tmp_path, "a")
    with pytest.raises(ValueError, match="grid"):
        read_scan(a.t1w, PROTOCOL)
    inputs = read_person(a, CPU)
    with pytest.raises(ValueError, match="distortion"):
        high_field_on_scan(inputs, PROTOCOL, "T1w", head_grid(inputs, PROTOCOL), distortion="x")
