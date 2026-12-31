"""A policy over several visits of a patient: the belief and the scans carry over, and the change between
visits is in the score. A small real mapping network; SIMULATED data."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core.seeding import generator_from_seed
from spectramr.infrastructure.training.scan_design import Plan
from spectramr.infrastructure.training.strategies.scan_agent_baselines import SCAN_BASELINES
from spectramr.infrastructure.training.strategies.scan_agent_episodes import EpisodeTrace
from spectramr.infrastructure.training.strategies.scan_agent_scoring import score_batch
from spectramr.infrastructure.training.strategies.scan_agent_visits import VISIT_PLANES

from .test_scan_agent_universal import _batch, _objective

pytest.importorskip("spectramr_io.pulseq")

PATIENTS = [("train", "brain/tumour", 0), ("train", "brain/healthy", 1)]
MENU = {
    "t1w": {"scan": {"tr_ms": 500, "te_ms": 15}},
    "t2w": {"scan": {"tr_ms": 4000, "te_ms": 90}},
    "pdw": {"scan": {"tr_ms": 2000, "te_ms": 15}},
}


def _visiting(monkeypatch, tmp_path, count: int = 3, **over):
    terms = over.pop("terms", None)
    course = {"now_days": [60, 90], "interval_days": [60, 120]}
    return _objective(
        monkeypatch, tmp_path, terms=terms,
        **{"menu": MENU, "state": "settings", "state_outputs": [], "limits": {"budget_s": 60},
           "visits": {"count": count, "course": course}, **over},
    )  # fmt: skip


def _roll(objective, name: str = "random", **kwargs):
    return objective.rollout(
        PATIENTS, [None] * 2, generator_from_seed(3), SCAN_BASELINES[name], **kwargs
    )


def test_every_patient_has_every_visit_and_the_rewards_sum_to_the_scores(
    monkeypatch, tmp_path
) -> None:
    objective = _visiting(monkeypatch, tmp_path)
    levels = []
    from spectramr.infrastructure.training.strategies import scan_agent_objective as module

    class Spy(module.EpisodeTerms):
        def level(self, maps, observation):
            out = super().level(maps, observation)
            levels.append((list(self.carried.visit), out))
            return out

    monkeypatch.setattr(module, "EpisodeTerms", Spy)
    roll = _roll(objective)
    assert [p[3] for p in roll.episode.patients] == [2, 2]
    assert (roll.alive[:-1] >= roll.alive[1:]).all()  # nobody pauses, so no return is cut
    assert (roll.found["seconds"] <= 3 * 60 + 1e-3).all()
    assert (roll.found["seconds"] > 60).all() and (roll.found["takes"].sum(1) >= 6).all()
    for b in range(2):
        want, seen = 0.0, [(v[b], x.value[b], x.change[b]) for v, x in levels]
        for visit in range(3):
            of = [row for row in seen if row[0] == visit]
            # What the change was worth when the visit began is owed by the visit before.
            want += float(of[0][1] - of[-1][1] - of[0][2])
        assert float(roll.rewards[:, b].sum()) == pytest.approx(want, abs=1e-4)
    assert (roll.found["change_error"] > 0).all()


def test_the_state_reads_the_visit_before(monkeypatch, tmp_path) -> None:
    objective = _visiting(monkeypatch, tmp_path)
    roll = _roll(objective)
    slots = objective.env.history_slots
    assert roll.history.shape[2] == 3 * slots
    menu = roll.planes.shape[2] - VISIT_PLANES
    begun = roll.planes[:, 0, -1, 0, 0]  # the share of the visits had
    first = begun == 0
    assert not roll.planes[first, 0, menu:].any() and not roll.history[first, 0, slots:].any()
    assert roll.planes[~first, 0, menu:].any() and roll.history[~first, 0, slots:].any()
    age = roll.history[-1, 0, slots:, -2]
    assert float(age[age > 0].min()) >= 60 / 365 and float(age.max()) <= 240 / 365


def test_visits_with_free_settings_may_have_different_numbers_of_scans(
    monkeypatch, tmp_path
) -> None:
    families = {"spin_echo": {"tr_ms": [300, 3000], "te_ms": [10, 90], "matrix": [16, 32]}}
    objective = _visiting(
        monkeypatch, tmp_path, 2, actions="settings", settings={"families": families, "slots": 6},
        baselines=["random"], menu={k: MENU[k] for k in ("t1w", "t2w")}, redo=True,
    )  # fmt: skip
    for seed in range(3):
        roll = objective.rollout(PATIENTS, [None] * 2, generator_from_seed(seed), sample=True)
        assert torch.isfinite(roll.rewards).all()
        assert roll.first_maps["t1_ms"].shape == roll.maps["t1_ms"].shape


@pytest.mark.parametrize("state", ["counts", "settings"])
def test_a_step_trains_and_a_pass_reports_the_change(monkeypatch, tmp_path, state) -> None:
    objective = _visiting(monkeypatch, tmp_path, 2, state=state, baselines=["fixed", "best_single"],
                          selection_patients=1)  # fmt: skip
    objective.patients_of = lambda batch: (PATIENTS, [None] * 2)
    for step in objective.step_configs({}):
        loss = step["closure"]()
        loss.backward()
        assert torch.isfinite(loss)
    out = score_batch(objective, _batch())
    for name in ("policy", "fixed", "best_single"):
        assert math.isfinite(float(out[f"val_agent_{name}_change_error"]))


def test_a_jointly_trained_network_learns_from_the_visit_reached(monkeypatch, tmp_path) -> None:
    objective = _visiting(monkeypatch, tmp_path, 2, joint=True, terms={"errors": {}})
    objective.patients_of = lambda batch: (PATIENTS, [None] * 2)
    steps = objective.step_configs({})
    assert [s["name"] for s in steps][-1] == "generator"
    assert all(torch.isfinite(step["closure"]()) for step in steps)


def test_the_trace_names_visit_and_day(monkeypatch, tmp_path) -> None:
    objective = _visiting(monkeypatch, tmp_path, 2)
    trace = EpisodeTrace(objective)
    roll = _roll(objective, on_scan=trace)
    for b, steps in enumerate(trace.steps):
        visits = [s["visit"] for s in steps]
        assert visits == sorted(visits) and set(visits) == {0, 1}
        begun = steps[visits.index(1)]
        assert begun["scans"] == ["t1w"] and begun["day"] >= 60
        assert sum(len(s["scans"]) for s in steps) <= int(roll.found["takes"][b].sum())


def test_a_plan_is_played_at_every_visit(monkeypatch, tmp_path) -> None:
    families = {"spin_echo": {"tr_ms": [300, 3000], "te_ms": [10, 90]}}
    objective = _visiting(
        monkeypatch, tmp_path, 2, actions="settings", settings={"families": families, "slots": 4},
        baselines=["fisher_design"], menu={k: MENU[k] for k in ("t1w", "t2w")},
    )  # fmt: skip
    plan: Plan = ((0, (0.5,) * objective.env.params),)
    roll = _roll(objective, "fisher_design", plans={"nominal": plan})
    assert roll.found["takes"].tolist() == [[4.0], [4.0]]  # localiser and plan, twice


def test_the_network_is_the_one_without_visits_when_none_are_set(monkeypatch, tmp_path) -> None:
    objective = _visiting(monkeypatch, tmp_path, visits=None)
    roll = _roll(objective, on_scan=lambda *a: None)  # else nothing of the state is kept
    assert "change_error" not in roll.found
    assert roll.history.shape[2] == objective.env.history_slots


def test_a_rank_joins_the_new_visits_of_the_others(monkeypatch, tmp_path) -> None:
    from spectramr.infrastructure.training.strategies import scan_agent_objective as module

    objective = _visiting(monkeypatch, tmp_path, 2)
    calls = []
    network = objective.mapper.forward
    monkeypatch.setattr(
        objective.mapper, "forward", lambda *a, **k: (calls.append(1), network(*a, **k))[1]
    )
    alone, own = _roll(objective), len(calls)
    objective.collective, asked = True, []
    monkeypatch.setattr(
        module,
        "wanted_by_any_rank",
        lambda wanted, device: bool(asked.append(wanted) or len(asked) < 200),
    )
    calls.clear()
    joined = _roll(objective)
    assert len(calls) > own  # it runs the network whenever another rank has to
    kept = len(alone.rewards)
    torch.testing.assert_close(joined.rewards[:kept], alone.rewards)
    assert not joined.rewards[kept:].any() and not joined.alive[kept:].any()
    torch.testing.assert_close(joined.found["change_error"], alone.found["change_error"])


FREE = {
    "actions": "settings", "baselines": ["random"], "redo": True, "limits": {"budget_s": 120},
    "menu": {k: MENU[k] for k in ("t1w", "t2w")},
    "settings": {"slots": 40, "max_scans": 32, "families": {
        "gradient_echo": {"tr_ms": [20, 40], "te_ms": [5, 10], "flip_deg": [10, 20]}}},
}  # fmt: skip


def test_a_localiser_taken_again_and_again_leaves_time_for_every_visit(
    monkeypatch, tmp_path
) -> None:
    """A spin-echo localiser beside free gradient echoes: ``max_scans`` does not count its redos."""
    objective = _visiting(monkeypatch, tmp_path, 2, **FREE)
    redo = objective.env.actions - 1

    def play(turn):
        episode, out = turn.episode, []
        for b, valid in enumerate(turn.valid.tolist()):
            retake = valid[redo] and episode.redone[b] < 20 * (episode.patients[b][3] + 1)
            out.append(redo if retake else 0 if valid[0] else turn.env.stop)
        return torch.tensor(out)

    roll = objective.rollout(PATIENTS, [None] * 2, generator_from_seed(0), play)
    assert roll.episode.done == [True, True] and [p[3] for p in roll.episode.patients] == [1, 1]


@pytest.mark.parametrize("visits", [None, {"count": 2}])
def test_an_unfinished_patient_is_never_scored(monkeypatch, tmp_path, visits) -> None:
    objective = _visiting(monkeypatch, tmp_path, visits=visits)
    monkeypatch.setattr(type(objective.env), "longest_episode", 1)
    with pytest.raises(RuntimeError, match=r"patients \[0, 1\] are still being scanned"):
        _roll(objective, "fixed")
