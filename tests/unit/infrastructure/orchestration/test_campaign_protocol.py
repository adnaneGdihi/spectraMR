"""``campaign.protocol`` through ``CampaignEvaluator.evaluate`` (SPEC-LIFECYCLE-001 H6-H8)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from spectramr.config.schemas.campaign import (
    CampaignConfigSchema,
    CampaignExperimentSchema,
    EvaluationConfigSchema,
)
from spectramr.config.schemas.evaluation_protocol import (
    DriftConfig,
    EvaluationProtocolSchema,
    ShiftTuple,
)
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.orchestration.campaign_evaluator import CampaignEvaluator
from spectramr.infrastructure.orchestration.campaign_state import CampaignState
from spectramr.infrastructure.orchestration.campaign_status import ExperimentStatus


def _exp(name, role="variant", **kw):
    return CampaignExperimentSchema(name=name, config=f"{name}.yaml", role=role, **kw)


def _arms(names, offset=0.0):
    out = {}
    for i, n in enumerate(names):
        rng = np.random.default_rng(i)
        out[n] = {"psnr": rng.normal(30 + i + offset, 0.1, 6)}
    return out


def _evaluate(monkeypatch, campaign, arms):
    ev = CampaignEvaluator(
        eval_config=EvaluationConfigSchema(
            metrics=["psnr"], per_sample_inference=False, compute_uncertainty=False
        )
    )
    state = CampaignState(
        campaign_name="c",
        campaign_dir="/tmp/none",
        experiments=[
            ExperimentStatus(
                name=n,
                config_path="x.yaml",
                role="baseline" if n == "B" else "variant",
                status="completed",
            )
            for n in arms
        ],
    )
    monkeypatch.setattr(ev, "_load_all_metrics", lambda _s: arms)
    return ev.evaluate(state, campaign=campaign)


def _seeded(group, seeds, role="variant"):
    return [_exp(f"{group}_seed{s}", role=role, tags={"seed": str(s), "arm": group}) for s in seeds]


def test_no_protocol_block_leaves_the_report_unchanged(monkeypatch):
    arms = _arms(["B", "X"])
    campaign = CampaignConfigSchema(name="c", experiments=[_exp("B", "baseline"), _exp("X")])
    report = _evaluate(monkeypatch, campaign, arms)
    assert report.protocol is None and "protocol" not in report.to_dict()
    assert not {"n_seeds", "under_seeded"} & set(report.leaderboard.columns)


def test_the_leaderboard_gets_n_seeds_and_the_shift_columns_and_the_block_is_stamped(monkeypatch):
    exps = [*_seeded("B", (1, 2, 3), "baseline"), *_seeded("X", (1, 2))]
    shift = ShiftTuple(field=3.0)
    campaign = CampaignConfigSchema(
        name="c",
        experiments=exps,
        protocol=EvaluationProtocolSchema(shift_axes=["field"], test_shift=shift),
    )
    arms = _arms([e.name for e in exps])
    report = _evaluate(monkeypatch, campaign, arms)
    board = report.leaderboard
    seeds = dict(zip(board["experiment"], board["n_seeds"], strict=True))
    assert seeds == {"B": 3, "X": 2}
    assert dict(zip(board["experiment"], board["under_seeded"], strict=True)) == {
        "B": False,
        "X": True,
    }
    assert (board["shift_field"] == 3.0).all() and {"mean", "std"} <= set(board.columns)
    assert report.to_dict()["protocol"]["declared"]["test_shift"]["field"] == 3.0


def test_a_final_protocol_with_an_under_seeded_arm_is_refused(monkeypatch):
    exps = [*_seeded("B", (1, 2, 3), "baseline"), *_seeded("X", (1, 2))]
    campaign = CampaignConfigSchema(
        name="c", experiments=exps, protocol=EvaluationProtocolSchema(final=True)
    )
    with pytest.raises(ConfigurationError, match="min_seeds"):
        _evaluate(monkeypatch, campaign, _arms([e.name for e in exps]))


def test_shift_axes_without_a_value_in_test_shift_are_refused_at_load():
    with pytest.raises(ValidationError, match="test_shift"):
        CampaignConfigSchema(
            name="c",
            experiments=[_exp("B", "baseline"), _exp("X")],
            protocol=EvaluationProtocolSchema(shift_axes=["field"]),
        )


def test_a_protocol_field_no_code_reads_is_refused_at_load():
    with pytest.raises(ValidationError, match="not read"):
        CampaignConfigSchema(
            name="c",
            experiments=[_exp("B", "baseline"), _exp("X")],
            protocol=EvaluationProtocolSchema(drift=DriftConfig()),
        )


def test_effective_robustness_is_computed_against_the_id_report(monkeypatch, tmp_path):
    names = ["B1", "B2", "B3", "M"]
    exps = [_exp("B1", "baseline"), _exp("B2"), _exp("B3"), _exp("M")]
    id_arms = {n: {"psnr": np.full(6, 28.0 + 2 * i)} for i, n in enumerate(names)}
    id_report = _evaluate(
        monkeypatch,
        CampaignConfigSchema(name="c", experiments=exps),
        {**id_arms, "B1": id_arms["B1"]},
    )
    path = tmp_path / "id.json"
    path.write_text(json.dumps(id_report.to_dict(), default=str))
    ood = {
        n: {"psnr": np.full(6, 24.0 + 2 * i + (3 if n == "M" else 0))} for i, n in enumerate(names)
    }
    campaign = CampaignConfigSchema(
        name="c",
        experiments=exps,
        protocol=EvaluationProtocolSchema(
            effective_robustness_baselines=["B1", "B2", "B3"], id_report=str(path)
        ),
    )
    er = _evaluate(monkeypatch, campaign, ood).protocol["effective_robustness"]["psnr"]
    assert er["er"]["M"] == pytest.approx(3.0) and er["er"]["B2"] == pytest.approx(0.0, abs=1e-9)


def test_a_classical_baseline_has_no_seed_so_it_is_outside_the_final_floor(monkeypatch):
    exps = [*_seeded("M", (1, 2, 3), "baseline"), _exp("C")]
    protocol = EvaluationProtocolSchema(
        final=True,
        shift_axes=["field"],
        test_shift=ShiftTuple(field=3.0),
        classical_baselines=["C"],
    )
    campaign = CampaignConfigSchema(name="c", experiments=exps, protocol=protocol)
    rows = _evaluate(monkeypatch, campaign, _arms([e.name for e in exps])).leaderboard
    by_arm = rows.drop_duplicates("experiment").set_index("experiment")
    assert by_arm.loc["C", "under_seeded"] == False and by_arm.loc["M", "n_seeds"] == 3  # noqa: E712
