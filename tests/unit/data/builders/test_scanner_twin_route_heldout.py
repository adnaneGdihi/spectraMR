"""A held-out scanner changes nothing that is trained on, and is served by the test pass."""

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.condition_schedule import ScheduleBook
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.scanner_twin_route import scanner_twin_datasets

_SCANNERS = {
    "far": {"snr0": {"brain": 5.0}, "field_t": 1.5, "b0_hz_max": 80.0},
    "near": {"snr0": {"brain": 60.0}},
    "other": {"snr0": {"brain": 90.0}, "acceleration": 2.0},
}


def _sets(names, held=(), test=False):
    twin = ScannerTwinConfigSchema(
        matrix=32, patients=["brain/healthy", "brain/tumour"],
        protocols={"t1w": {"tr_ms": 500, "te_ms": 15}}, protocol_of={"brain": ["t1w"]},
        scanners={n: _SCANNERS[n] for n in names}, heldout_scanners=list(held),
        train_patients=2, probe_patients=1, heldout_patients=2, epoch_items=4,
    )  # fmt: skip
    data = DataConfigSchema(
        dataset_type="scanner_twin",
        processing={"enable_kspace_normalization": False, "enable_image_normalization": False},
    )
    twin = twin.model_copy(update={"held_out_as_validation": test})
    return scanner_twin_datasets(data.model_copy(update={"scanner_twin": twin}), SeedPlan(master=7))


def _same(a, b):
    assert a.keys() == b.keys()
    for key, value in a.items():
        same = torch.equal(value, b[key]) if torch.is_tensor(value) else value == b[key]
        assert same, key


def _open(train):
    train.bind_schedule(ScheduleBook(4, lambda e: torch.tensor([[0, 0], [1, 1], [2, 0], [3, 1]])))
    train.set_epoch(0)
    return train


def test_training_probe_and_seen_scanners_are_bit_identical_without_the_held_out_one():
    # Listed first, so that anything read by the position of a scanner would move.
    train, probe = _sets(["far", "near", "other"], held=["far"])
    plain_train, plain_probe = _sets(["near", "other"])
    assert train.cells == plain_train.cells and len(train.heldout_cells) == 2
    assert all(c.preset == "far" for c in train.heldout_cells) and not plain_train.heldout_cells
    for a, b in ((_open(train), _open(plain_train)), (probe, plain_probe)):
        assert len(a) == len(b)
        for i in range(len(a)):
            _same(a[i], b[i])
    train.bind_device("cpu")
    plain_train.bind_device("cpu")
    assert train.evaluation["lesion_cnr"] == plain_train.evaluation["lesion_cnr"]
    assert train.evaluation_digest != plain_train.evaluation_digest


def test_the_test_pass_serves_the_seen_scanners_as_before_and_then_the_held_out_one():
    _, served = _sets(["far", "near", "other"], held=["far"], test=True)
    _, plain = _sets(["near", "other"], test=True)
    for i in range(len(plain)):
        _same(served[i], plain[i])
    away = [served[i] for i in range(len(plain), len(served))]
    assert len(away) == 4 and {int(i["condition_index"]) for i in away} == {4, 5}
    assert all(i["file_id"].endswith("-far") for i in away)
    assert {i["subject_id"] for i in away} == {plain[i]["subject_id"] for i in range(len(plain))}
    assert len({served[i]["file_id"] for i in range(len(plain), len(served))}) == 4


def test_provenance_names_the_held_out_scanner(tmp_path):
    import json

    train, _ = _sets(["far", "near"], held=["far"])
    train.write_provenance(tmp_path)
    record = json.loads((tmp_path / "scanner_twin" / "provenance.json").read_text())
    assert list(record["scanners"]) == ["near"] and list(record["heldout_scanners"]) == ["far"]
