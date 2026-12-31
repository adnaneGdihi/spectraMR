import pytest
import torch

from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.datasets import _scanned_patients as scanned
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets.scanner_twin import _ScannerTwinDataset
from tests.unit.data.plane.datasets._scanned_helpers import PROTOCOL, config, tree

pytest.importorskip("spectramr_io.measured_labels")

_CLUSTER = {
    "source": "clustering",
    "contrast": "AXT1",
    "order": ["csf", "cortical_grey", "white_matter"],
}
_LONG = {"family": "spin_echo", "tr_ms": 4000, "te_ms": 100}


def _render(cfg):
    patients = scanned.ScannedPatients(cfg)
    who = patients.volunteer("brain/scan", "train", SeedPlan(master=1), 0)
    return patients, patients.render("brain/scan", 5, who, "cpu", 3.0)


def test_the_three_object_modes_are_registered() -> None:
    assert sorted(scanned.OBJECT_MODES) == ["fit", "frozen", "labels"]


def test_frozen_keeps_the_image_on_the_twins_grid(tmp_path) -> None:
    patients, maps = _render(config(tree(tmp_path)))
    assert maps.pd.shape == (64, 64) and maps.oversample == 2
    assert maps.label_names == ("unlabelled",) and "frozen_contrast" in maps.record
    assert patients.record()["checked_share_of_head"] == 0.0
    assert patients.record()["contrast_b_validated_on_real_data"] is False


def test_labels_take_effective_values(tmp_path) -> None:
    values = {
        name: {"t1_ms": 900.0, "t2_ms": 90.0}
        for name in ("white_matter", "cortical_grey", "csf", "fat", "muscle")
    }
    cfg = config(tree(tmp_path), object="labels", labels=_CLUSTER, tissue_values=values)
    cfg = cfg.model_copy(update={"matrix": 128})
    patients, maps = _render(cfg)
    assert set(maps.t1_ms[maps.pd > 0].tolist()) == {900.0}
    assert patients.record()["objects_rendered"] == 1


def test_fit_uses_every_contrast_and_says_what_it_checked(tmp_path) -> None:
    cfg = config(
        tree(tmp_path, contrasts=("AXT1", "AXT2", "AXFLAIR")), object="fit", fit_noise_fraction=0.02, fit_max_undetermined=1.0,
        contrasts={"AXT1": PROTOCOL, "AXT2": _LONG, "AXFLAIR": _LONG | {"te_ms": 15}},
    )  # fmt: skip
    patients, maps = _render(cfg)
    record = patients.record()
    assert maps.pd.shape == (64, 64) and maps.oversample == 2
    assert torch.isfinite(maps.t1_ms).all()
    assert 0.0 <= record["undetermined_share_of_head"] <= 1.0
    assert record["checked_share_of_head"] == 0.0  # three contrasts, three unknowns: nothing spare
    assert cfg.scan is not None
    strict = cfg.scan.model_copy(update={"fit_max_undetermined": 0.0})
    if record["undetermined_share_of_head"] > 0:
        with pytest.raises(ValueError, match="fit_max_undetermined"):
            _render(cfg.model_copy(update={"scan": strict}))


def test_the_limits_of_a_fit_decide_what_is_undetermined_and_are_recorded(tmp_path) -> None:
    root = tree(tmp_path, contrasts=("AXT1", "AXT2", "AXFLAIR"))

    def share(limits):
        cfg = config(
            root, object="fit", fit_noise_fraction=0.02,
            fit_max_undetermined=1.0, contrasts={"AXT1": PROTOCOL, "AXT2": _LONG, "AXFLAIR": _LONG | {"te_ms": 15}},
            **limits,
        )  # fmt: skip
        record = _render(cfg)[0].record()
        return record["undetermined_share_of_head"], record.get("fit_limits")

    usual, unset = share({})
    strict, said = share({"fit_limits": {"max_density": 0.5}})
    assert unset is None and said["max_density"] == 0.5
    assert strict > usual


def test_a_scanned_patient_is_its_volunteer_in_the_split_records(tmp_path) -> None:
    cfg = config(tree(tmp_path))
    twins = _ScannerTwinDataset(cfg, TwinScanner(cfg), SeedPlan(master=1), "train")
    records = twins._records(2)
    assert [r["subject_id"] for r in records] == [twins.volunteer("brain/scan", i) for i in (0, 1)]
    assert len({r["file_id"] for r in records}) == 2
    assert not any("synthetic_seed" in r for r in records)
