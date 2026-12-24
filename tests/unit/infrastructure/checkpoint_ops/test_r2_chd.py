"""SPEC-LIFECYCLE-001 U2: the CHD certificate as an operation reproduces the golden exactly."""

import pytest
import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.r2_chd_op import R2CHDOpConfig
from spectramr.infrastructure.checkpoint_ops import r2_chd as op
from spectramr.infrastructure.checkpoint_ops import registry
from tests.fixtures.calibration_cohort import Scale, cohort
from tests.unit.infrastructure.checkpoint_ops._calibration_support import (
    ctx_of,
    golden_text,
    normalised,
    op_config,
    run_through_runner,
)

pytestmark = pytest.mark.unit

KNOBS = {"beta": 0.2, "delta": 0.05, "n_calibration": 4, "foreground_threshold": None, "seed": 0}


@pytest.fixture(autouse=True)
def _one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _ctx(tmp_path, batches=None):
    cfg = op_config(R2CHDOpConfig, **KNOBS, weight_part="generator")
    return ctx_of(cfg, Scale(0.9), Scale(0.0), batches or cohort(), tmp_path)


def test_registered_with_the_declared_traits():
    entry = registry.get_checkpoint_op("r2_chd")
    assert entry.stage is LifecycleStage.CALIBRATE and entry.loaders == ("calibration",)
    assert entry.needs_model is True and entry.cls.max_sources == 1
    assert set(entry.required_witnesses) == {
        "operation_declaration_resolves",
        "calibration_split_disjoint",
    }


@pytest.mark.parametrize("batch", [None, 1])
def test_the_operation_reproduces_the_characterisation_golden_exactly(batch, tmp_path):
    result = op.R2CHD().run(_ctx(tmp_path, cohort(batch=batch)))
    assert normalised(result.report.certificate, tmp_path) == golden_text("r2_chd")


def test_the_certificate_lands_in_the_manifest_and_the_threshold_in_ops(tmp_path):
    state = op.R2CHD().run(_ctx(tmp_path)).state
    entry = state["meta"]["manifest"]["certificates"]["r2_chd"]
    provenance = entry.pop("provenance")
    assert provenance["seed"] == 0 and provenance["weights_sha256"]
    threshold = state["ops"]["r2_chd"]["chd_threshold"]
    assert threshold.dtype == torch.float64 and float(threshold) == entry["threshold"]


def test_the_production_floor_and_unknown_knobs_are_refused():
    with pytest.raises(ValueError, match="n_calibration"):
        R2CHDOpConfig(seed=0, n_calibration=9)
    with pytest.raises(ValueError, match="extra_forbidden"):
        R2CHDOpConfig(seed=0, output_artefact="x.json")


def test_a_full_loop_through_the_runner_with_the_real_witnesses(tmp_path, monkeypatch):
    block = {"beta": 0.2, "delta": 0.05, "n_calibration": 10, "seed": 0}
    result, back, _ = run_through_runner(
        tmp_path, monkeypatch, "r2_chd", block, Scale(0.0), cohort(per_subject=8)
    )
    cert = back["meta"]["manifest"]["certificates"]["r2_chd"]
    assert cert["threshold"] == result.report.certificate["threshold"]
    assert "chd_threshold" in back["ops"]["r2_chd"]
