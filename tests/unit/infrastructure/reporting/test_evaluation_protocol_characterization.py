"""Characterization (green) of the code the evaluation-protocol prototypes will change (SPEC-LIFECYCLE-001 U6, H6, H9)."""

import inspect
from pathlib import Path

import pytest

from spectramr.config.schemas.campaign import CampaignConfigSchema, CampaignExperimentSchema
from spectramr.config.schemas.enums import ShiftAxis
from spectramr.infrastructure.orchestration.campaign_evaluator import CampaignEvaluator
from spectramr.infrastructure.reporting.tables.main_results import _format_value
from spectramr.models.generators.classical_sense_backbone import ClassicalSenseBackbone

SRC = Path(__file__).resolve().parents[4] / "src" / "spectramr"


# U6 changed on purpose: the npz now has one writer (the ensemble reducer) and a declared ensemble's file is not swallowed.
def test_the_uncertainty_npz_has_one_writer_and_the_evaluator_reads_it():
    writers = [
        p.name
        for p in SRC.rglob("*.py")
        # Array writes route through WriterService.write_arrays; a bare savez still counts.
        if ("savez" in (t := p.read_text()) or "write_arrays(" in t)
        and ("uncertainties=" in t or "getattr(bundle, k)" in t)
    ]
    assert writers == ["ensemble_reducer.py"]


def test_evaluate_uncertainty_skips_a_missing_npz_and_reads_a_present_one_through_the_raising_reader():
    src = inspect.getsource(CampaignEvaluator._evaluate_uncertainty)
    assert "read_uncertainty_estimates(" in src and "load_uncertainty_bundle" not in src
    assert "No uncertainty estimates for" in src and "skipping calibration" in src
    assert (
        src.count("except Exception as e:") == 1
    )  # the per-experiment metrics only, not the ensembles


def test_main_results_prints_mean_and_std():
    assert _format_value(1.0, 0.5, 2) == "1.00 ± 0.50"


def _arm(name: str, seed: str) -> CampaignExperimentSchema:
    return CampaignExperimentSchema(
        name=name, config=f"{name}.yaml", tags={"seed": seed, "arm": "g"}
    )


def test_a_single_seed_replicate_group_is_rejected_and_two_seeds_are_accepted():
    with pytest.raises(ValueError, match="alone in their replicate group"):
        CampaignConfigSchema(name="c", experiments=[_arm("g_s1", "1")])
    CampaignConfigSchema(name="c", experiments=[_arm("g_s1", "1"), _arm("g_s2", "2")])


def test_the_classical_sense_backbone_is_parameter_free():
    assert ClassicalSenseBackbone.parameter_free is True


def test_shift_axis_is_declared_in_enums_only():
    assert ShiftAxis.__module__ == "spectramr.config.schemas.enums"
