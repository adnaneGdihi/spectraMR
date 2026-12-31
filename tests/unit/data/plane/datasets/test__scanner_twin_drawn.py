"""The second kind of ``item_mix``: items outside the schedule that depend on (epoch, index) alone.
SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_drawn import ScannerTwinDrawnDataset
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner


def _dataset(seed=1):
    config = ScannerTwinConfigSchema.model_validate(
        {
            "item": "session", "matrix": 64, "patients": ["brain/healthy", "brain/tumour"],
            "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}},
            "protocol_of": {"brain": ["t1w", "pdw"]}, "epoch_items": 8, "train_patients": 4,
        }
    )  # fmt: skip
    plan = SeedPlan(master=seed)
    return ScannerTwinDrawnDataset(config, TwinScanner(config), plan)


def test_an_item_is_a_function_of_the_seed_epoch_and_index():
    first, again = _dataset(), _dataset()
    first.set_pass(1)
    again.set_pass(1)
    a, b = first[3], again[3]
    assert torch.equal(a["observed_contrasts"], b["observed_contrasts"])
    assert a["subject_id"] == b["subject_id"] and a["subject_id"].startswith("sim-train-")
    again.set_pass(2)
    assert not torch.equal(a["observed_contrasts"], again[3]["observed_contrasts"])
    other = _dataset(seed=2)
    other.set_pass(1)
    assert not torch.equal(a["observed_contrasts"], other[3]["observed_contrasts"])
    assert len(first) == 8 and len(first.split_records()) == 8
