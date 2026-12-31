"""What ``scan_record`` serves is what the scan was played with."""

import pytest
import torch

pytest.importorskip("spectramr_io")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_task import degradations
from spectramr.core.scan_faults import FAULT_NAMES
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

_CLEAN = {"snr0": {"brain": 12.0}, "acceleration": 1.0, "b1_range": (1.0, 1.0), "b0_hz_max": 0.0}


def _item(preset, item="session", record=True, protocols=None, **config):
    protocols = protocols or {"a": {"tr_ms": 500, "te_ms": 15}, "b": {"tr_ms": 3000, "te_ms": 80}}
    made = ScannerTwinConfigSchema(
        item=item, matrix=32, patients=["brain/healthy"], scan_record=record, protocols=protocols,
        protocol_of={"brain": list(protocols)}, scanners={"s": _CLEAN | preset}, **config,
    )  # fmt: skip
    cell = "session" if item == "session" else "a"
    built = TwinScanner(made).build(
        cell, patient_class="brain/healthy", preset="s", patient_seed=3, item_seed=5, coil_seed=1
    )
    return made, built


def _of(item, name, row=0):
    return float(item["fault_strength"][row, FAULT_NAMES.index(name)])


def test_a_clean_scan_has_only_noise_and_every_fault_of_it_is_known():
    _, item = _item({})
    assert item["fault_strength"].shape == (2, len(FAULT_NAMES))
    assert bool(item["fault_known"].all())
    present = {n for i, n in enumerate(FAULT_NAMES) if item["fault_strength"][:, i].any()}
    assert present == {"noise"}
    assert not item["motion_path"].any()


_ERRORS = {
    "gradient_delay_us": (2.0, 3.0, 0.0),
    "eddy": [(0.004, 10.0), (-0.002, 50.0)],
    "gradient_scale_error": (0.01, -0.02, 0.0),
    "motion": {"kind": "step", "translation_mm": 3.0, "rotation_deg": 2.0},
}


def test_every_fault_that_is_on_is_labelled_with_its_size():
    preset = {
        "errors": _ERRORS, "b0_hz_max": 40.0, "b1_range": (0.8, 0.8), "acceleration": 2.0,
        "digitiser": {"bits": 8}, "concomitant": True, "receive": {"echo": {"shift": [2.0, 0.0, 0.0]}},
    }  # fmt: skip
    config, item = _item(preset)
    assert _of(item, "gradient_delay") == 3.0
    assert _of(item, "eddy") == pytest.approx(0.006)
    assert _of(item, "gradient_scale") == pytest.approx(0.02)
    assert _of(item, "b1") == pytest.approx(0.2)
    assert _of(item, "echo") == 2.0
    assert 0 < _of(item, "b0") < 40
    assert _of(item, "digitiser") == 2.0**-7
    assert _of(item, "concomitant") == pytest.approx(1 / 3)
    assert 0.3 < _of(item, "undersampling") < 0.6
    present = {n for i, n in enumerate(FAULT_NAMES) if item["fault_strength"][:, i].any()}
    found = degradations(config, config.scanners["s"])
    assert present == {*found["input_only"], *found["input_and_target"]} - {"receive_bias"}


def test_the_path_is_that_of_each_scan_and_the_strength_is_its_size():
    _, item = _item({"errors": {"motion": _ERRORS["motion"]}})
    path = item["motion_path"]
    assert path.shape == (2, 6, 32)
    assert not torch.equal(path[0], path[1])  # each scan moves on its own
    assert not path[:, 2:5].any()  # in the plane: x, y and the turn about z
    assert path[:, 0].unique().numel() == 4  # one step in each of the two scans
    assert _of(item, "motion") > 0


def test_lines_along_x_name_the_path_in_the_patient_axes():
    kwargs = {"item": "scan", "protocols": {"a": {"tr_ms": 500, "te_ms": 15}}}
    only_x = {"errors": {"gradient_delay_us": (4.0, 0.0, 0.0), "motion": _ERRORS["motion"]}}
    _, rows = _item(only_x, **kwargs)
    _, columns = _item(only_x, phase_encode_axis=-1, **kwargs)
    torch.testing.assert_close(rows["motion_path"], columns["motion_path"])


def test_averages_keep_the_path_of_every_repetition():
    kwargs = {"item": "scan", "protocols": {"a": {"tr_ms": 500, "te_ms": 15, "averages": 2}}}
    drift = {"errors": {"motion": {"kind": "drift", "translation_mm": 3.0}}}
    _, item = _item(drift, **kwargs)
    x = item["motion_path"][0, 0]
    assert x[0] == pytest.approx(-float(x[-1])) and bool((x.diff() * x.diff()[0] > 0).all())


def test_a_single_scan_serves_the_record_and_the_scanner_fields():
    _, item = _item({"b0_hz_max": 20.0, "errors": _ERRORS}, item="scan")
    assert item["fault_strength"].shape == (1, len(FAULT_NAMES))
    assert item["error_b0_hz"].shape == (1, 32, 32) and bool(item["error_b0_hz"].any())
    assert item["error_faults"].shape == (len(FAULT_NAMES),)


def test_a_contrast_that_was_not_scanned_is_unknown():
    _, item = _item({}, contrast_sets={"count": (1, 1), "required": ["a"]})
    present = item["contrast_present"].bool()
    assert bool(item["fault_known"][present].all()) and not item["fault_known"][~present].any()


def test_off_by_default_and_out_of_the_digest():
    config, item = _item({}, record=False)
    assert "fault_strength" not in item and "scan_record" not in stated(config)
    _, served = _item({}, record=True)
    for key in ("input", "target", "contrast_kspace"):
        assert torch.equal(item[key], served[key])


def test_a_kind_without_the_record_refuses_it():
    with pytest.raises(ValueError, match="scan_record"):
        ScannerTwinConfigSchema(item="course", course={}, scan_record=True)


def test_the_stated_noise_is_that_of_the_served_kspace_and_the_label_that_of_the_image():
    protocols = {
        "fine": {"tr_ms": 500, "te_ms": 15},
        "coarse": {"tr_ms": 3000, "te_ms": 80, "matrix": 16},
    }
    for acceleration in (1.0, 2.0):
        noisy, clean = (
            _item({"snr0": {"brain": snr}, "acceleration": acceleration}, protocols=protocols)[1]
            for snr in (12.0, 1e9)
        )
        left = noisy["contrast_kspace"] * noisy["scale"] - clean["contrast_kspace"] * clean["scale"]
        for i in range(2):
            held = left[i][:, noisy["contrast_mask"][i].bool()]
            stated = noisy["acquisition_vector"][i, 10] * noisy["scale"]
            assert float(torch.view_as_real(held).std() / stated) == pytest.approx(1.0, rel=0.12)
        share = 1.0 - _of(noisy, "undersampling")
        full = _item({"snr0": {"brain": 12.0}}, protocols=protocols)[1]
        assert _of(noisy, "noise") == pytest.approx(_of(full, "noise") * share**0.5, rel=1e-3)
