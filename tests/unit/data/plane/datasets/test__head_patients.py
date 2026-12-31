"""A T1-weighted volume as a patient. The volume is made of balls in balls; all data is SIMULATED."""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from spectramr_io.measured_labels import class_values

from spectramr.core.seeding import SeedPlan
from spectramr.data.encodings import write_nifti
from spectramr.data.plane.datasets import _scanner_twin_play
from spectramr.data.plane.datasets._head_patients import HEAD_CLASSES, head_facts, require_head
from spectramr.data.plane.datasets._scanner_twin_ids import volunteer_of
from tests.unit.data.plane.datasets._twin_items import DEVICES, twin_config, twin_item, twin_scanner

HEAD = "brain/head"
#: Outer radius of the white matter, the grey, the fluid, the skull and the fat, in mm.
RADII, VOXEL, SIZE = (55.0, 60.0, 63.0, 69.0, 75.0), 2.0, (88, 92, 90)


def volume() -> np.ndarray:
    """``(right, front, top)``, with a ball of fluid at the subject's front left."""
    axes = [np.arange(n) * VOXEL - n * VOXEL / 2 for n in SIZE]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    r = np.sqrt(x**2 + y**2 + z**2)
    image = np.select([r < edge for edge in RADII], [1.0, 0.76, 0.40, 0.0, 1.1], 0.0)
    image[(x + 25) ** 2 + (y - 25) ** 2 + z**2 < 12**2] = 0.40
    return (700 * image).astype(np.float32)


@pytest.fixture(scope="module")
def heads(tmp_path_factory):
    folder = tmp_path_factory.mktemp("t1w")
    for name in "abc":
        write_nifti(torch.from_numpy(volume())[None], np.diag([VOXEL] * 3 + [1.0]), folder / f"{name}.nii.gz")  # fmt: skip
    return {"pattern": str(folder / "{subject}.nii.gz"), "train": ["a"], "probe": ["b"], "heldout": ["c"],
            "below_top_mm": [63.0, 63.0]}  # fmt: skip


def _maps(row, seed=3, **over):
    return twin_scanner(HEAD, head=row, matrix=64, **over).render(HEAD, seed, "a", "a")


def test_the_shells_have_their_size_their_place_and_the_values_of_the_library(heads):
    maps = _maps(heads)
    assert maps.pd.shape == (128, 128) and maps.fov_mm == (224.0, 224.0)
    white, fluid = (layer.pd / layer.pd.amax() for layer in (maps.layers[0], maps.layers[2]))
    assert float(white.sum()) * 1.75**2 == pytest.approx(np.pi * (55**2 - 12**2), rel=0.1)
    inside = fluid.clone()
    y, x = torch.meshgrid(*[(torch.arange(128) - 64) * 1.75] * 2, indexing="ij")
    inside[(x**2 + y**2).sqrt() > 50] = 0
    row, column = ((inside * axis).sum() / inside.sum() for axis in (y, x))
    assert float(row) == pytest.approx(-25, abs=3)  # the front is up,
    assert float(column) == pytest.approx(25, abs=3)  # and the subject's left on the right
    assert float(maps.t1_ms[64, 64]) == pytest.approx(class_values("white_matter", 3.0)["t1"], rel=0.01)  # fmt: skip


def test_the_axes_of_the_file_do_not_matter(heads, tmp_path):
    turned = torch.from_numpy(volume()).permute(2, 0, 1).flip(1)[None]
    affine = np.zeros((4, 4))
    affine[2, 0], affine[0, 1], affine[1, 2], affine[3, 3] = VOXEL, -VOXEL, VOXEL, 1.0
    write_nifti(turned.contiguous(), affine, tmp_path / "a.nii.gz")
    other = _maps(heads | {"pattern": str(tmp_path / "{subject}.nii.gz")})
    torch.testing.assert_close(other.pd, _maps(heads).pd)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("item", ["scan", "session"])
def test_it_is_served_and_the_field_and_a_value_change_it(heads, item, device):
    row = {"volunteer": "a", "device": device}
    plain = twin_item(HEAD, item, head=heads, **row)
    dark = twin_item(HEAD, item, head=heads | {"values": {"fat": {"pd": 0.2}}}, **row)
    assert plain["input"].isfinite().all() and plain["target"].any()
    assert (plain["input"] - dark["input"]).abs().max() > 0.005


def test_a_seed_draws_a_depth_and_a_scanner_survives_a_worker(heads):
    scanner = twin_scanner(HEAD, head=heads | {"below_top_mm": [40, 80]}, matrix=32)
    depth = [scanner.render(HEAD, s, "a", "a").record["below_top_mm"] for s in (1, 2, 1)]
    assert depth[0] == depth[2] != depth[1] and all(40 <= d <= 80 for d in depth)
    sent = pickle.dumps(scanner)
    assert len(sent) < volume().nbytes  # a worker reads its own volumes
    again = pickle.loads(sent)
    assert again.render(HEAD, 1, "a", "a").record["below_top_mm"] == depth[0]


def test_the_tissues_are_played_in_one_slice(heads, monkeypatch):
    engine, places = _scanner_twin_play._engine(), []

    def play(*args, offset_mm, **kw):
        places.append(offset_mm)
        return engine.play(*args, offset_mm=offset_mm, **kw)

    monkeypatch.setattr(_scanner_twin_play, "_engine", lambda: SimpleNamespace(play=play))
    twin_item(HEAD, "scan", head=heads, volunteer="a")
    assert len(places) >= 5 and set(places) == {0.0}


def test_people_checks_and_provenance(heads):
    scanner = twin_scanner(HEAD, head=heads)
    who = [volunteer_of(scanner, SeedPlan(1), s, HEAD, 5) for s in ("train", "probe", "heldout")]
    assert who == ["a", "b", "c"] and list(HEAD_CLASSES) == [HEAD]
    require_head(twin_config(HEAD, head=heads))
    facts = head_facts(twin_config(HEAD, head=heads))
    assert json.dumps(facts) and facts["head"]["object"].startswith("shares")


def test_a_volume_without_a_head_is_named(heads, tmp_path):
    write_nifti(torch.zeros(1, 40, 40, 40), np.diag([VOXEL] * 3 + [1.0]), tmp_path / "a.nii.gz")
    with pytest.raises(ValueError, match=r"scanner_twin\.head: .*a\.nii\.gz"):
        _maps(heads | {"pattern": str(tmp_path / "{subject}.nii.gz")})
