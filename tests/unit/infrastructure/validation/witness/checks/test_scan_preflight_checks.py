"""The scan pre-flight of the audit: each planted value fails with the message of the run's own check."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.witness.checks import scan_preflight_checks as checks
from tests.unit.pipelines._scan_arms import arm

TWIN = Path(__file__).parents[6] / (
    "experiments/inprogress/scanner_twin/scanner_twin_radial_spiral.yaml"
)
RAW = "dataset_type: kspace\npairing: {contrasts: [T1, T2]}\n"
MEASURED = "acquisition: {phase_encode_axis: -2, acquired_pe_lines: measured}\n"
CROPPED = "processing: {image_domain_crop_or_pad: [6, 5]}\n"


def _run(check, settings):
    return check(SimpleNamespace(settings=settings))


@pytest.mark.parametrize(
    ("data", "scan_import", "key"),
    [
        (RAW, "{contrast: T1W}", "data.scan_import.contrast"),
        (RAW + MEASURED, "{readout_axis: first}", "data.scan_import.readout_axis"),
        (RAW + CROPPED, "{readout_oversampling: remove}", "data.scan_import.readout_oversampling"),
    ],
)
def test_a_value_that_inference_would_refuse_fails(tmp_path, data, scan_import, key):
    good = _run(checks.scan_import_settled, arm(tmp_path, data, "{format: h5}"))
    assert good.passed
    data += f"scan_import: {scan_import}\n"
    bad = _run(checks.scan_import_settled, arm(tmp_path, data, "{format: h5}"))
    assert not bad.passed and bad.yaml_keys == (key,) and key in bad.message


def _twin(tmp_path, name=None, **options):
    config = yaml.safe_load(TWIN.read_text())
    if name:
        config["data"]["scanner_twin"]["protocols"][name].update(options)
    path = tmp_path / "twin.yaml"
    path.write_text(yaml.safe_dump(config))
    return TrainingSettings.from_yaml(str(path))


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("radial", {"flip_deg": 120}),
        ("spiral", {"flip_deg": 120}),
        ("radial", {"tr_ms": 7}),
        ("spiral", {"tr_ms": 7}),
        ("cartesian", {"te_ms": 0.5}),
    ],
)
def test_a_protocol_the_library_refuses_fails(tmp_path, name, options):
    bad = _run(checks.twin_protocols_playable, _twin(tmp_path, name, **options))
    assert not bad.passed and f"data.scanner_twin.protocols.{name} on brain" in bad.message


def test_a_playable_twin_and_an_arm_without_one_pass(tmp_path):
    assert _run(checks.twin_protocols_playable, _twin(tmp_path)).passed
    assert _run(checks.twin_protocols_playable, arm(tmp_path, RAW, "{format: h5}")).passed


@pytest.mark.parametrize("name", ["phase_contrast_recon", "flow4d_brain"])
def test_the_sequence_of_a_flow_arm_is_written_too(tmp_path, name):
    config = yaml.safe_load(TWIN.with_name(f"scanner_twin_{name}.yaml").read_text())
    path = tmp_path / "flow.yaml"
    path.write_text(yaml.safe_dump(config))
    assert _run(checks.twin_protocols_playable, TrainingSettings.from_yaml(str(path))).passed
    protocols = config["data"]["scanner_twin"]["protocols"]
    first = next(iter(protocols))
    protocols[first]["te_ms"] = 0.5
    path.write_text(yaml.safe_dump(config))
    bad = _run(checks.twin_protocols_playable, TrainingSettings.from_yaml(str(path)))
    assert not bad.passed and f"protocols.{first}" in bad.message


def test_the_slices_it_writes_for_are_those_of_the_librarys_patients():
    twin = pytest.importorskip("spectramr_io.patient_twin")
    from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
    from spectramr.config.schemas.data.scanner_twin_connected_body import BODY
    from spectramr.config.schemas.data.scanner_twin_rodent import RODENTS

    for anatomy, thick in ((a, row.slice_mm) for a, row in ANATOMIES.items() if a not in (*RODENTS, BODY)):
        spec = twin.PatientSpec(anatomy, "healthy", 1)
        maps = twin.render_patient(
            spec, matrix=64, fov_mm=(400.0, 400.0), field_t=3.0, device="cpu"
        )
        assert maps.slice_mm == thick, anatomy
    rodent = pytest.importorskip("spectramr_io.rodent")
    for anatomy, who in RODENTS.items():
        spec = rodent.RodentSpec(*who)
        maps = rodent.render_rodent(spec, matrix=16, fov_mm=ANATOMIES[anatomy].fov_mm, field_t=7.0)
        assert maps.slice_mm == ANATOMIES[anatomy].slice_mm, anatomy
