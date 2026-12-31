"""A label volume of the user as a patient. The volumes are made up; all data is SIMULATED."""

import json
import pickle

import numpy as np
import pytest
import torch
from spectramr_io.measured_labels import class_values

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.scanner_twin_route import scanner_twin_datasets
from spectramr.data.encodings import write_nifti
from spectramr.data.plane.datasets._labelled_patients import (
    LABELLED_CLASSES,
    labelled_facts,
    require_labelled,
)
from spectramr.data.plane.datasets._scanner_twin_ids import volunteer_of
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_patient_checks import require_patients_of
from spectramr.data.plane.datasets._scanner_twin_preflight import unplayable_protocols
from tests.unit.data.plane.datasets._label_volumes import head, write_heads
from tests.unit.data.plane.datasets._twin_items import DEVICES, twin_config, twin_item, twin_scanner

BRAIN = "brain/labelled"


@pytest.fixture(scope="module")
def heads(tmp_path_factory):
    return write_heads(tmp_path_factory.mktemp("heads"))


def _where(maps, name):
    """Mean (row, column) of a tissue, from the middle of the image."""
    found = (maps.labels == maps.label_names.index(name)).nonzero().float().mean(0)
    return (found + 0.5 - maps.labels.shape[0] / 2).tolist()


def _maps(row, matrix=64, seed=3, subject="a", **over):
    return twin_scanner(BRAIN, labelled=row, matrix=matrix, **over).render(
        BRAIN, seed, subject, "a"
    )


def test_the_tissues_lie_where_the_file_has_them_with_the_values_of_the_library(heads):
    maps = _maps(heads)
    assert maps.pd.shape == (128, 128) and maps.fov_mm == (224.0, 224.0)
    (up, _), (_, across) = _where(maps, "gas"), _where(maps, "csf")
    assert up < -20 and across > 10  # front of the head up, the subject's left on the right
    white = maps.labels == maps.label_names.index("white_matter")
    assert maps.t1_ms[white].unique().item() == pytest.approx(
        class_values("white_matter", 3.0)["t1"]
    )
    assert (white.sum() * 1.75**2).item() == pytest.approx(
        (head()[:, :, 20] == 3).sum() * 16, rel=0.03
    )
    assert not maps.pd[0, 0] and maps.t1_ms.min() > 0


def test_the_axes_of_the_file_do_not_matter(heads, tmp_path):
    turned = torch.from_numpy(head()).permute(2, 0, 1).flip(1)[None]
    affine = np.zeros((4, 4))
    affine[2, 0], affine[0, 1], affine[1, 2], affine[3, 3] = 5.0, 4.0, 4.0, 1.0
    write_nifti(turned.contiguous(), affine, tmp_path / "a.nii.gz")
    other = _maps(heads | {"pattern": str(tmp_path / "{subject}.nii.gz")})
    assert torch.equal(other.labels, _maps(heads).labels)


def test_finer_voxels_than_the_cells_are_averaged(tmp_path):
    row = write_heads(tmp_path, voxel=(2.0, 2.0, 5.0), shape=(96, 104, 40))
    coarse, fine = _maps(row, matrix=16), _maps(row, matrix=64)
    assert coarse.pd.shape == (32, 32)
    assert coarse.pd.mean() == pytest.approx(fine.pd.mean().item(), rel=0.02)
    assert ((coarse.pd > 0) & (coarse.pd < 0.6)).any()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("item", ["scan", "session", "stack", "volume"])
def test_it_is_served_by_every_kind_that_lists_it(heads, item, device):
    row = {"labelled": heads, "volunteer": "a", "device": device}
    plain = twin_item(BRAIN, item, **row)
    air = twin_item(BRAIN, item, susceptibility=True, **row)
    assert plain["input"].isfinite().all() and plain["target"].any()
    assert (plain["input"] - air["input"]).abs().max() > 0.005


def test_a_slab_holds_the_drawn_slice_and_its_neighbours(heads):
    row = heads | {"slice_z_mm": [-20, 20]}
    scanner = twin_scanner(BRAIN, "volume", labelled=row)
    layers = scanner.volume(BRAIN, 3, "a", "a")
    first = layers[0].record["slice"]
    assert [m.record["slice"] for m in layers] == list(range(first, first + 4))
    middle = scanner.render(BRAIN, 3, "a", "a")
    assert torch.equal(middle.labels, layers[2].labels)
    drawn = {scanner.render(BRAIN, seed, "a", "a").record["slice_z_mm"] for seed in range(30)}
    assert {-20.0, 20.0} <= drawn <= {float(z) for z in range(-20, 21, 5)}


def test_each_subject_is_in_one_set(heads):
    row = heads | {"train": ["a", "b"], "probe": ["c"], "heldout": ["d"]}
    scanner = twin_scanner(BRAIN, labelled=row)
    plan = SeedPlan(3)
    sets = {
        split: {volunteer_of(scanner, plan, split, BRAIN, i) for i in range(6)}
        for split in ("train", "probe", "heldout")
    }
    assert sets == {"train": {"a", "b"}, "probe": {"c"}, "heldout": {"d"}}


def test_values_of_the_user_take_the_place_of_the_librarys(heads):
    maps = _maps(heads | {"values": {"fat": {"t1_ms": 300, "pd": 0.5}}})
    fat = maps.labels == maps.label_names.index("fat")
    assert set(maps.t1_ms[fat].tolist()) == {300.0} and set(maps.pd[fat].tolist()) == {0.5}


def test_a_lesion_of_the_volume_is_the_lesion_of_the_item(heads, tmp_path):
    names = heads["names"] | {7: "tumour_core"}
    item = twin_item(BRAIN, matrix=64, labelled=heads | {"names": names}, volunteer="a")
    assert item["lesion_mask"].any()


def test_an_implant_and_an_inserted_lesion_go_into_it(heads):
    lesion = {
        "brain/labelled": {"kind": "ms_lesion", "radius_mm": [8, 9], "tissues": ["white_matter"]}
    }
    implant = {"brain/labelled": {"kind": "screw", "at_mm": [0, 0, 0]}}
    maps = _maps(heads, inserted_lesions=lesion, implants=implant)
    assert maps.lesion.any() and "metal" in maps.label_names
    assert (
        "implants"
        in twin_scanner(BRAIN, "volume", labelled=heads, implants=implant)
        .volume(BRAIN, 3, "a", "a")[0]
        .record
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"slice_mm": 3.0}, "are 5 mm thick"),
        ({"slice_z_mm": [150, 160]}, "has slices from"),
        ({"names": {0: "background", 3: "csf"}}, "no entry for the labels"),
    ],
)
def test_a_volume_that_does_not_fit_the_block_is_refused(heads, change, message):
    with pytest.raises(ValueError, match=message):
        _maps(heads | change)


def test_tissue_outside_the_field_of_view_is_refused(heads):
    with pytest.raises(ValueError, match=r"fov_mm\.brain: .* needs 1\d\d mm"):
        _maps(heads, fov_mm={"brain": 120})


def test_a_file_of_other_than_whole_numbers_is_refused(heads, tmp_path):
    write_nifti(torch.full((1, 8, 8, 8), 0.5), np.eye(4), tmp_path / "a.nii.gz")
    with pytest.raises(ValueError, match="whole numbers"):
        _maps(heads | {"pattern": str(tmp_path / "{subject}.nii.gz")})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"names": {0: "background", 1: "brain_juice"}}, "brain_juice"),
        ({"names": {0: "background", 1: "stroke"}}, "stroke"),
    ],
)
def test_the_audit_asks_for_the_values_before_any_file(heads, change, message):
    config = twin_config(BRAIN, labelled=heads | {"pattern": "/nowhere/{subject}.nii"} | change)
    with pytest.raises(ValueError, match=message):
        require_patients_of(config)
    whole = {"stroke": {"t1_ms": 1200, "t2_ms": 120, "pd": 0.9, "adc_mm2_s": 4e-4}}
    require_labelled(twin_config(BRAIN, labelled=heads | {"names": {1: "stroke"}, "values": whole}))


def test_a_run_splits_by_subject_and_writes_what_it_read(heads, tmp_path):
    implant = {"brain": {"kind": "screw", "at_mm": [0, 0, 0]}}
    row = heads | {"train": ["a", "b"], "probe": ["c"], "heldout": ["d"]}
    heads_of_d = write_heads(tmp_path, ("a", "b", "c", "d"))["pattern"]
    config = twin_config(
        BRAIN, labelled=row | {"pattern": heads_of_d}, implants=implant, susceptibility=True,
        r2_prime="published", train_patients=4, probe_patients=1, heldout_patients=2, epoch_items=2,
    )  # fmt: skip
    off = {"enable_kspace_normalization": False, "enable_image_normalization": False}
    data = DataConfigSchema(dataset_type="scanner_twin", processing=off)
    data = data.model_copy(update={"scanner_twin": config})
    assert unplayable_protocols(data) == []
    train, probe = scanner_twin_datasets(data, SeedPlan(master=7))
    assert {r["subject_id"] for r in train.split_records()} == {"a", "b"}
    assert {r["subject_id"] for r in probe.split_records()} == {"c"}
    assert probe[0]["input"].isfinite().all()
    train.write_provenance(tmp_path)
    said = json.loads((tmp_path / "scanner_twin" / "provenance.json").read_text())
    assert said["labelled"]["probe"] == ["c"] and said["implants"]["devices"]["brain"]
    assert said["r2_prime"]["source"] == "published"


def test_provenance_names_the_volumes(heads):
    assert labelled_facts(twin_config("brain/healthy")) == {}
    facts = labelled_facts(twin_config(BRAIN, labelled=heads))["labelled"]
    assert facts["pattern"] == heads["pattern"] and facts["train"] == ["a"]
    assert set(LABELLED_CLASSES) == {"brain/labelled", "knee/labelled"}


def test_the_air_is_magnetised_along_the_field_of_the_scanner(heads):
    scanner = twin_scanner(BRAIN, labelled=heads, susceptibility=True, scanner={"b0_axis": "x"})
    maps = scanner.render(BRAIN, 3, "a", "a")
    along = twin_scanner(BRAIN, labelled=heads, susceptibility=True)
    across, usual = scanner.gas.of(maps, b0=(1.0, 0.0, 0.0)), along.gas.of(maps)
    assert across.any() and not torch.allclose(across, usual, atol=0.1)


def test_the_air_is_solved_for_the_scanners_of_a_field_alone(heads):
    scanner = twin_scanner(BRAIN, labelled=heads, susceptibility=True, scanner={"b0_axis": "x"})
    row = scanner.config.scanners["a"]
    other = row.model_copy(update={"field_t": 0.3, "b0_axis": "z"})
    scanner.config = scanner.config.model_copy(update={"scanners": {"a": row, "b": other}})
    scanner = TwinScanner.for_item(scanner.config, serves_kspace=False)
    for field_t, directions in ((scanner.config.field_t, {(1.0, 0.0, 0.0)}), (0.3, {None})):
        volume = scanner.gas._labelled._volume("a", field_t, torch.device("cpu"))
        assert set(volume.b0_hz) == directions


def test_a_scanner_sent_to_a_worker_knows_the_air_of_its_volumes(heads):
    scanner = twin_scanner(BRAIN, labelled=heads, susceptibility=True)
    sent = pickle.loads(pickle.dumps(scanner))
    here, there = (s.gas.of(s.render(BRAIN, 3, "a", "a")) for s in (scanner, sent))
    assert here.any() and torch.equal(here, there)
