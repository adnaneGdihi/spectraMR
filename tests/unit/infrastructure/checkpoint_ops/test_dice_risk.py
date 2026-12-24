"""SPEC-LIFECYCLE-001 U2: the Dice-risk certificate as an operation reproduces the golden exactly."""

import pytest
import torch

from spectramr.config.schemas.dice_risk_op import DiceRiskOpConfig
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.checkpoint_ops import dice_risk as op
from spectramr.infrastructure.checkpoint_ops import registry
from tests.fixtures.calibration_cohort import Scale, cohort
from tests.unit.infrastructure.checkpoint_ops._calibration_support import (
    ctx_of,
    golden_text,
    normalised,
    run_through_runner,
)

pytestmark = pytest.mark.unit

KNOBS = {"alpha": 0.3, "delta": 0.05, "segmenter_backend": "label_dice", "n_classes": 5}


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _ctx(tmp_path):
    return ctx_of(DiceRiskOpConfig(**KNOBS), Scale(0.9), Scale(0.0), cohort(), tmp_path)


def test_registered_with_the_declared_traits():
    entry = registry.get_checkpoint_op("dice_risk")
    assert entry.stage is LifecycleStage.CALIBRATE and entry.loaders == ("calibration",)
    assert entry.needs_model is True and entry.cls.max_sources == 1


def test_the_operation_reproduces_the_characterisation_golden_exactly(tmp_path):
    result = op.DiceRisk().run(_ctx(tmp_path))
    assert normalised(result.report.certificate, tmp_path) == golden_text("dice_risk")


def test_the_certificate_lands_in_the_manifest_and_the_bound_in_ops(tmp_path):
    state = op.DiceRisk().run(_ctx(tmp_path)).state
    entry = state["meta"]["manifest"]["certificates"]["dice_risk"]
    provenance = entry.pop("provenance")
    assert provenance["seed"] is None and provenance["segmenter_backend"] == "label_dice"
    bound = state["ops"]["dice_risk"]["dice_risk_certificate"]
    assert bound.dtype == torch.float64 and float(bound) == entry["certified_risk_upper_bound"]


def test_an_unknown_segmenter_backend_and_unknown_knobs_are_refused():
    with pytest.raises(ValueError, match="segmenter_backend"):
        DiceRiskOpConfig(segmenter_backend="nope")
    with pytest.raises(ValueError, match="extra_forbidden"):
        DiceRiskOpConfig(checkpoint_path="x.pt")


def test_a_full_loop_through_the_runner_with_the_real_witnesses(tmp_path, monkeypatch):
    result, back, _ = run_through_runner(
        tmp_path, monkeypatch, "dice_risk", KNOBS, Scale(0.9), cohort()
    )
    cert = back["meta"]["manifest"]["certificates"]["dice_risk"]
    assert (
        cert["certified_risk_upper_bound"]
        == result.report.certificate["certified_risk_upper_bound"]
    )
