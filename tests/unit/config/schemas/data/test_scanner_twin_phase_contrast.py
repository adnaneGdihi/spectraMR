"""``data.scanner_twin.phase_contrast``: what the kind takes and what it refuses, by name."""

import copy
from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

PC = {"family": "phase_contrast", "tr_ms": 20, "te_ms": 6, "flip_deg": 20}
GRE = {"family": "gradient_echo", "tr_ms": 20, "te_ms": 6, "flip_deg": 20}


def _config(block=None, *, anatomy="heart", scanner=None, protocol=None, **over):
    row: dict[str, Any] = {
        "item": "phase_contrast",
        "patients": [f"{anatomy}/healthy"],
        "protocols": {"pc": protocol or PC},
        "protocol_of": {anatomy: ["pc"]},
        "scanners": {"a": {"snr0": {anatomy: 6.0}} | (scanner or {})},
        "phase_contrast": block or {},
    }
    return ScannerTwinConfigSchema(**copy.deepcopy(row | over))


@pytest.mark.parametrize("anatomy", ["heart", "abdomen", "brain"])
def test_the_anatomies_with_vessels_are_served(anatomy):
    assert _config(anatomy=anatomy).phase_contrast.heart_phases == 1


def test_the_kind_and_its_family_go_together():
    with pytest.raises(ValueError, match="family phase_contrast is played by item: phase_contrast"):
        _config(protocol=GRE)
    with pytest.raises(ValueError, match="family phase_contrast is played by item: phase_contrast"):
        _config(item="scan", phase_contrast=None)
    with pytest.raises(ValueError, match="phase_contrast is read by item: phase_contrast: declare"):
        _config(item="scan", protocol=GRE)


@pytest.mark.parametrize("anatomy", ["knee", "prostate"])
def test_an_anatomy_without_vessels_is_refused(anatomy):
    with pytest.raises(ValueError, match="have no named vessels"):
        _config(anatomy=anatomy)


@pytest.mark.parametrize(
    ("scanner", "over", "name"),
    [
        ({"offset_mm": 5.0}, {}, "scanners.a.offset_mm"),
        ({"n_coils": 2}, {}, "scanners.a.n_coils"),
        ({}, {"play_sum": "tissues"}, "play_sum: tissues"),
        ({}, {"scan_sum": "separable"}, "scan_sum: separable"),
        ({}, {"blood_outflow": False}, "blood_outflow: false"),
        ({}, {"blood_flow": {}}, "blood_flow is read by item"),
        ({"artefacts": {"spike": 0.5}}, {}, "artefacts is read by item"),
        ({"target_scanner": "ideal"}, {}, "target_scanner is read by item"),
        ({}, {"phase_encode_axis": -1}, "phase_encode_axis: -1 is read by item"),
        ({}, {"matrix": [64, 96]}, "is not square"),
    ],
)
def test_what_is_not_simulated_is_named(scanner, over, name):
    with pytest.raises(ValueError, match=name):
        _config(scanner=scanner, **over)


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"jet": {"vessel": "vena_cava"}}, "jet.vessel: 'vena_cava' is not in"),
        ({"jet": {"vessel": "aorta", "narrowing": [0.5, 0.96]}}, "narrowing needs 0 < low"),
        ({"jet": {"vessel": "aorta", "peak_cm_s": [300, 200]}}, "peak_cm_s needs 0 < low"),
        ({"speeds": {"carotid": {"systolic_cm_s": [1, 2], "diastolic_cm_s": [1, 2]}}}, "carotid"),
        ({"speed_scale": [0.0, 1.0]}, "speed_scale needs 0 < low"),
        ({"line_sampling": "per_phase"}, "needs heart_phases above 1"),
        ({"profile": "turbulent"}, "laminar"),
        ({"venc": 1.5}, "venc"),
    ],
)
def test_a_value_without_meaning_is_refused(block, message):
    with pytest.raises(ValueError, match=message):
        _config(block)


def test_equispaced_lines_are_not_drawn_per_phase():
    block = {"heart_phases": 2, "line_sampling": "per_phase"}
    assert _config(block).phase_contrast.line_sampling == "per_phase"
    with pytest.raises(ValueError, match="equispaced of scanners"):
        _config(block, scanner={"line_pattern": "equispaced"})


def test_the_block_left_out_is_in_no_digest():
    from spectramr.config.schemas.data.scanner_twin_options import drop_options_left_off

    plain = ScannerTwinConfigSchema()
    state = plain.model_dump(mode="json")
    drop_options_left_off(plain, state)
    assert "phase_contrast" not in state


def test_the_arteries_along_their_path_are_an_option_of_a_brain_in_one_slice():
    path = {"cerebral_vessels": "path"}
    assert _config(path, anatomy="brain").phase_contrast.cerebral_vessels == "path"
    late = {"jet": {"vessel": "sagittal_sinus", "peak_cm_s": [60, 90]}}
    assert _config(path | late, anatomy="brain").phase_contrast.jet.peak_cm_s == (60, 90)
    for block, anatomy in ((path, "heart"), (path | {"volume": {}}, "brain")):
        with pytest.raises(ValueError, match="path is for patients of a brain in one slice"):
            _config(block, anatomy=anatomy)
    jet = {"vessel": "middle_cerebral_left", "peak_cm_s": [100, 200]}
    with pytest.raises(ValueError, match=r"jet\.peak_cm_s: the volume flow sets the speed"):
        _config(path | {"jet": jet}, anatomy="brain")
    with pytest.raises(ValueError, match="'disc' or 'path'"):
        _config({"cerebral_vessels": "tube"}, anatomy="brain")


def test_the_disc_left_as_it_is_is_not_stated():
    from spectramr.config.schemas.data.scanner_twin_options import stated

    assert "cerebral_vessels" not in stated(_config(anatomy="brain").phase_contrast)
    path = stated(_config({"cerebral_vessels": "path"}, anatomy="brain").phase_contrast)
    assert path["cerebral_vessels"] == "path"
