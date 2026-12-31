"""``data.scanner_twin.corrects``: the errors that are the task. SIMULATED."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import drop_options_left_off
from spectramr.config.schemas.data.scanner_twin_task import degradations

ARMS = Path(__file__).parents[5] / "experiments/inprogress/scanner_twin"
STEP = {"kind": "step", "translation_mm": 3.0, "reference_pose": "kspace_centre"}
STILL = {"snr0": {"brain": 12.0}, "acceleration": 1.0, "b1_range": [1, 1]}


def _config(corrects, protocol=None, **scanner):
    return ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/healthy"],
        protocols={"p": {"tr_ms": 500, "te_ms": 15, "target_averages": 1} | (protocol or {})},
        protocol_of={"brain": ["p"]},
        scanners={"a": STILL | {"errors": {"motion": STEP}} | scanner},
        corrects=corrects,
    )


def test_a_declared_task_is_the_only_error_of_the_input_alone():
    config = _config(["motion"])
    assert degradations(config, config.scanners["a"]) == {
        "input_only": ["motion"],
        "input_and_target": ["b0", "noise"],
    }


@pytest.mark.parametrize(
    ("corrects", "scanner", "message"),
    [
        (["motion"], {"acceleration": 2.0}, "undersampling"),
        (["motion", "eddy"], {}, "names \\['eddy'\\]"),
        ([], {}, "distinct names"),
        (["motoin"], {}, "Input should be"),
        (["motion"], {"errors": {"motion": {**STEP, "reference_pose": "mean"}}}, "kspace_centre"),
        (["motion"], {"target_receive": "uniform"}, "wire or dielectric"),
    ],
)
def test_a_task_that_does_not_hold_is_refused(corrects, scanner, message):
    with pytest.raises(ValidationError, match=message):
        _config(corrects, **scanner)


def test_an_error_of_size_zero_is_no_task():
    for name, errors in {
        "motion": {"motion": {**STEP, "translation_mm": 0.0}}, "eddy": {"eddy": [[0.0, 10.0]]}
    }.items():  # fmt: skip
        with pytest.raises(ValidationError, match="names"):
            _config([name], errors=errors)
    for name, scale, errors in (
        ("motion", "motion", {"motion": STEP}),
        ("gradient_delay", "delay", {"gradient_delay_us": [2.0, 0.0, 0.0]}),
    ):
        errors = errors | {"draw": {"scales": {"brain": {scale: [0, 0]}}}}
        with pytest.raises(ValidationError, match="names"):
            _config([name], errors=errors)


def test_noise_is_the_input_s_alone_without_a_noisy_target():
    with pytest.raises(ValidationError, match="noise"):
        _config(["motion"], protocol={"target_averages": None})


def test_off_resonance_is_the_task_against_an_ideal_target():
    config = _config(["motion", "b0"], target_scanner="ideal")
    assert degradations(config, config.scanners["a"])["input_only"] == ["motion", "b0"]


def test_a_k_space_centre_pose_needs_one_line_per_excitation():
    with pytest.raises(ValidationError, match="needs protocols of"):
        _config(None, protocol={"family": "echo_planar", "tr_ms": 4000, "te_ms": 40})


def test_options_left_off_are_in_no_dump():
    config = _config(None, errors={"motion": {"kind": "step", "translation_mm": 3.0}})
    state = config.model_dump(mode="json")
    drop_options_left_off(config, state)
    assert "corrects" not in state and "target_receive" not in state["scanners"]["a"]
    assert "reference_pose" not in state["scanners"]["a"]["errors"]["motion"]


@pytest.mark.parametrize(
    "arm", ["motion_correction", "deformation_correction", "several_degradations"]
)
def test_the_correction_arms_are_healthy_and_declare_their_task(arm):
    data = yaml.safe_load((ARMS / f"scanner_twin_{arm}.yaml").read_text())
    twin = DataConfigSchema(**data["data"]).scanner_twin
    assert twin.corrects and all(p.endswith("/healthy") for p in twin.patients)
    text = (ARMS / f"scanner_twin_{arm}.yaml").read_text()
    assert "lesion" not in text
