"""SPEC-LIFECYCLE-001 U2/U4: the OOD-gate declarations (green shape tests)."""

import dataclasses

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.ood_gate import (
    FitOODGateConfig,
    FitOODGateReport,
    GateDecision,
    GroupReport,
    OODGroupingConfig,
)

_BINS = {"low": (0.0, 1.0), "mid": (1.0, 2.0), "high": (2.0, 9.0)}


def test_gate_decision_fields_match_the_signature_table():
    names = [f.name for f in dataclasses.fields(GateDecision)]
    assert names == [
        "case_id",
        "score",
        "group",
        "p_value",
        "alpha",
        "n_group",
        "verdict",
        "action",
    ]
    d = GateDecision("a", 0.1, None, 0.5, 0.1, 99, "accept", "model")
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.score = 1.0  # type: ignore[misc]


def test_fit_config_defaults_and_size_floor():
    cfg = FitOODGateConfig()
    assert (cfg.alpha, cfg.score, cfg.aggregation, cfg.groups) == (0.1, "ndcr", "pooled", None)
    assert cfg.size_floor == 9
    assert FitOODGateConfig(alpha=0.05).size_floor == 19


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_alpha_outside_open_unit_interval_raises(alpha):
    with pytest.raises(ValidationError):
        FitOODGateConfig(alpha=alpha)


def test_configs_are_frozen_and_forbid_extras():
    cfg = FitOODGateConfig()
    with pytest.raises(ValidationError):
        cfg.alpha = 0.2  # type: ignore[misc]
    with pytest.raises(ValidationError):
        FitOODGateConfig(lr=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        OODGroupingConfig(by="field_strength", bins=_BINS, pool=True)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        FitOODGateConfig(aggregation="mean")  # type: ignore[arg-type]


def test_grouping_defaults_and_unknown_enum_values_raise():
    g = OODGroupingConfig(by="field_strength", bins=_BINS)
    assert (g.min_group_size, g.small_group, g.unseen_group) == (None, "raise", "reject")
    with pytest.raises(ValidationError):
        OODGroupingConfig(by="vendor", bins=_BINS)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        OODGroupingConfig(by="field_strength", bins=_BINS, unseen_group="pool")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bins",
    [{"a": (0.0, 1.5), "b": (1.0, 2.0)}, {"a": (1.0, 1.0)}, {"a": (2.0, 1.0)}, {}],
)
def test_overlapping_or_empty_bins_raise(bins):
    with pytest.raises(ValidationError):
        OODGroupingConfig(by="field_strength", bins=bins)


def test_touching_half_open_bins_are_legal():
    OODGroupingConfig(by="field_strength", bins={"a": (0.0, 1.5), "b": (1.5, 3.0)})


def test_report_shape():
    r = FitOODGateReport(
        alpha=0.1, score="ndcr", aggregation="pooled", num_volumes=99,
        groups={"__marginal__": GroupReport(bin=None, n=99, pooled=False)},
        unseen_group="reject", min_group_size=9, table_sha256="x", degenerate_fraction=0.0,
        weights_sha256="w", input_sampling="retrospective", transform_signature="t",
        calibration_manifest_sha256="c", split_check={"status": "ok", "key_kind": "subject"},
        num_subjects=99, acceleration=4.0, mask_family="equispaced",
    )  # fmt: skip
    assert r.tie_rule == "ge" and r.unit.startswith("one volume per subject")
    with pytest.raises(ValidationError):
        r.tie_rule = "gt"  # type: ignore[misc]
