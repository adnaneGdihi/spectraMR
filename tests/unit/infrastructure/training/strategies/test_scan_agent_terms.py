"""The reward's further terms: agreement with the measured k-space, and the faults of the scans. A small
real mapping network; SIMULATED data."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.core.scan_faults import FAULT_NAMES
from spectramr.core.seeding import generator_from_seed
from spectramr.infrastructure.training.strategies.scan_agent_baselines import SCAN_BASELINES
from spectramr.infrastructure.training.strategies.scan_agent_scoring import score_batch
from spectramr.infrastructure.training.strategies.scan_agent_state import mapped, planes_of
from spectramr.infrastructure.training.strategies.scan_agent_terms import (
    EpisodeTerms,
    fault_error,
    kspace_error,
)

from .test_scan_agent_universal import _batch, _network, _objective, _train
from .test_scan_agent_visits import MENU, PATIENTS, _visiting

pytest.importorskip("spectramr_io.pulseq")

BASE = {"menu": MENU, "state_outputs": [], "limits": {"budget_s": 60}, "baselines": ["random"]}
FREE = {
    "actions": "settings",
    "settings": {
        "families": {
            "spin_echo": {"tr_ms": [300, 3000], "te_ms": [10, 90]},
            "inversion_recovery": {"tr_ms": [1000, 4000], "te_ms": [10, 40], "ti_ms": [100, 900]},
        },
        "slots": 4,
    },
}
BLIND = {"error_weight": 0, "lesion_boost": 0, "truth_free": True, "kspace_weight": 1.0}


@pytest.mark.parametrize("free", [False, True])
def test_the_true_maps_explain_the_kspace_and_wrong_ones_do_not(
    monkeypatch, tmp_path, free
) -> None:
    objective = _objective(monkeypatch, tmp_path, terms=None, **BASE, **(FREE if free else {}))
    env = objective.env
    episode = env.reset(PATIENTS, ["nominal"] * 2)
    actions = [0, 1]  # with free settings two families share a slot
    env.step(episode, actions, [[0.6] * env.params] * 2 if free else None)
    observation = env.observe(episode)
    truth = env.truth(episode, observation["scale"])
    wrong = {**truth, "t1_ms": 3 * truth["t1_ms"], "t2_ms": truth["t2_ms"] / 3}
    good, bad = (kspace_error(env, m, observation, episode) for m in (truth, wrong))
    assert (good < 0.5).all() and (bad > 1.3 * good).all()


def test_a_reward_without_truth_never_moves_with_the_truth(monkeypatch, tmp_path) -> None:
    objective = _objective(monkeypatch, tmp_path, terms=None, reward=BLIND, **BASE)

    def rewards():
        return objective.rollout(
            PATIENTS, [None] * 2, generator_from_seed(1), SCAN_BASELINES["random"],
            on_scan=lambda *a: None,
        )  # fmt: skip

    first = rewards()
    truth = objective.env.truth

    def another(episode, scale):
        found = truth(episode, scale)
        return {
            **found, "t1_ms": 2 * found["t1_ms"], "map_mask": 1 - found["map_mask"],
            "lesion_mask": 1 - found["lesion_mask"],
        }  # fmt: skip

    objective.env.truth = another
    second = rewards()
    assert torch.equal(first.rewards, second.rewards) and first.rewards.any()
    assert not torch.equal(first.error, second.error)
    assert "kspace_error" in first.found


def test_the_gain_compares_both_maps_on_the_same_scans(monkeypatch, tmp_path) -> None:
    reward = {"error_weight": 0, "uncertainty_weight": 0, "kspace_weight": 1.0}
    objective = _objective(monkeypatch, tmp_path, terms=None, reward=reward, **BASE)
    seen = []
    roll = objective.rollout(
        PATIENTS, [None] * 2, generator_from_seed(1), SCAN_BASELINES["fixed"],
        on_scan=lambda episode, maps, error: seen.append((maps, objective.env.observe(episode))),
    )  # fmt: skip
    (before, old), (after, now) = seen[:2]
    rescaled = {**before, "pd": before["pd"] * (old["scale"] / now["scale"])[:, None, None, None]}
    # The first two rows were had after one step, whatever the later ones were.
    had = SimpleNamespace(scans_of=lambda episode: [[("spin_echo", 1.0)] * 3] * 2)
    want = kspace_error(had, rescaled, now, None) - kspace_error(had, after, now, None)
    assert torch.allclose(roll.rewards[0], want, atol=1e-5)


def test_estimated_faults_are_rewarded_and_the_told_ones_are_read(monkeypatch, tmp_path) -> None:
    network = _network(error_outputs=("faults",))
    objective = _objective(
        monkeypatch, tmp_path, network, None, redo=True, state="settings",
        faults={"read": ["motion"], "estimate": ["noise", "undersampling"], "reward_weight": 0.5},
        **{**BASE, "state_outputs": ["faults"]},
    )  # fmt: skip
    roll = objective.rollout(PATIENTS, [None] * 2, generator_from_seed(1), sample=True)
    at = [FAULT_NAMES.index(n) for n in ("noise", "undersampling")]
    truth = roll.episode.notes[..., at].amax(1)
    want = (roll.maps["faults"][:, at] - truth).abs().mean(1)
    assert torch.allclose(roll.found["fault_error"], want)
    assert torch.allclose(fault_error(roll.maps, roll.episode, ["noise", "undersampling"]), want)
    assert list(_train(objective)) == ["policy"]
    out = score_batch(objective, _batch())
    assert {"val_agent_policy_fault_error", "val_agent_policy_redos"} <= set(out)
    assert out["val_agent_random_redos"] == 0


def test_a_joint_network_is_trained_on_the_faults_of_its_scans(monkeypatch, tmp_path) -> None:
    network = _network(error_outputs=("faults",))
    objective = _objective(monkeypatch, tmp_path, network, {"errors": {}}, joint=True, **BASE)
    assert objective.env.fault_notes is not None
    before = network.errors.heads["faults"].weight.clone()
    assert "generator" in _train(objective)
    assert not torch.equal(network.errors.heads["faults"].weight, before)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"reward": {"kspace_weight": 1.0}, "menu": {**MENU, "post": {
            "scan": {"tr_ms": 500, "te_ms": 15, "contrast_minutes": 5}}}}, "no signal formula for menu row 'post'"),
        ({"state": "settings", "faults": {"estimate": ["noise"], "reward_weight": 1.0}},
         "no faults output"),
    ],
)  # fmt: skip
def test_what_a_term_cannot_be_computed_from_is_refused(monkeypatch, tmp_path, over, match) -> None:
    with pytest.raises(ValueError, match=match):
        _objective(monkeypatch, tmp_path, terms=None, **{**BASE, **over})


@pytest.mark.parametrize("again", ["average", "redo"])
def test_a_scan_taken_again_earns_no_kspace_gain(monkeypatch, tmp_path, again) -> None:
    reward = {"error_weight": 0, "uncertainty_weight": 0, "kspace_weight": 1.0}
    objective = _objective(monkeypatch, tmp_path, terms=None, reward=reward, redo=True, **BASE)
    env = objective.env
    steps = iter([[env.actions - 1 if again == "redo" else 0, 1]])

    def play(turn):
        return torch.tensor(next(steps, [env.stop] * 2))

    roll = objective.rollout(PATIENTS, [None] * 2, generator_from_seed(1), play,
                             on_scan=lambda *a: None)  # fmt: skip
    assert roll.rewards[0, 0] == 0 and roll.rewards[0, 1] != 0
    assert roll.found["seconds"][0] == 2 * objective.env.menu.seconds["nominal", 0]


def _spread(maps: dict) -> dict:
    """The maps with a variance that grows across the image, so a moved region shows."""
    ramp = torch.linspace(-4, 4, 32)
    return {k: v * 0 + ramp if v.shape[-1] == 32 and "log_var" in k else v for k, v in maps.items()}


def test_a_reward_without_truth_reads_one_region_through_a_visit(monkeypatch, tmp_path) -> None:
    reward = {**BLIND, "kspace_weight": 0, "allow_uncertainty_only": True}
    objective = _visiting(monkeypatch, tmp_path, 2, reward=reward)
    env = objective.env
    episode = env.reset(PATIENTS, [None] * 2)
    terms = EpisodeTerms(objective, episode)
    observation = env.observe(episode)
    maps = _spread(mapped(objective, observation))
    first = terms.level(maps, observation).graded
    env.step(episode, [1, 1])
    observation = env.observe(episode)
    level = terms.level(maps, observation)
    assert torch.equal(level.graded.unsure, first.unsure) and first.unsure.all()
    env.step(episode, [env.stop, 0])
    terms.first = maps
    terms.next_visit(maps, env.observe(episode), level)
    assert not torch.equal(terms.shown[0], first.weight[0])  # a new visit, a new region
    assert torch.equal(terms.shown[1], first.weight[1])


def test_a_baseline_is_graded_on_the_region_of_its_first_images(monkeypatch, tmp_path) -> None:
    objective = _objective(monkeypatch, tmp_path, terms=None, reward=BLIND,
                           scanners=["nominal", "low"], **BASE)  # fmt: skip
    seen, level = [], EpisodeTerms.level

    def spy(self, maps, observation):
        out = level(self, maps, observation)
        seen.append(self.shown)
        return out

    monkeypatch.setattr(EpisodeTerms, "level", spy)
    for watch in (None, lambda *a: None):
        objective.rollout(PATIENTS, [None] * 2, generator_from_seed(1), SCAN_BASELINES["fixed"],
                          on_scan=watch)  # fmt: skip
    assert seen[0].any() and torch.equal(seen[0], seen[-1])


def test_nothing_is_reconstructed_before_a_scanner_is_chosen(monkeypatch, tmp_path) -> None:
    objective = _objective(monkeypatch, tmp_path, terms=None, reward=BLIND,
                           scanners=["nominal", "low"], **BASE)  # fmt: skip
    env, looks = objective.env, []
    terms = EpisodeTerms(objective, env.reset(PATIENTS, [None] * 2))
    monkeypatch.setattr(env, "observe", lambda episode: looks.append(episode))
    terms.look()
    assert not looks and terms.shown is None


@pytest.mark.parametrize("state", ["counts", "settings"])
@pytest.mark.parametrize("free", [False, True])
def test_the_state_tells_which_scan_a_redo_repeats(monkeypatch, tmp_path, state, free) -> None:
    over = {**BASE, **(FREE if free else {}), "state": state, "limits": {"budget_s": 200}}
    objective = _objective(monkeypatch, tmp_path, terms=None, redo=True, **over)
    env = objective.env

    def played(order):
        episode = env.reset(PATIENTS[:1], ["nominal"])
        for k in order:
            env.step(episode, [k], [[0.2 + 0.3 * k] * env.params] if free else None)
        observation = env.observe(episode)
        found = planes_of(objective, mapped(objective, observation), episode, observation)
        assert objective.strategy._agent_nets(*found)[0].shape == (1, env.actions)
        return episode, found

    for order in ((0, 1), (1, 0)):
        episode, (planes, _, history) = played(order)
        choices = len(env.choices)
        mark = [0.0] * choices
        mark[order[-1]] = 1.0
        assert planes[0, -choices - 1 : -1, 0, 0].tolist() == mark
        cost = env.step(episode, [env.actions - 1], [[0.0] * env.params] if free else None)[0]
        assert float(planes[0, -1, 0, 0]) == pytest.approx(cost * 60 / 200)
        if state == "settings":
            slot = episode.last[0].slot
            assert history[0, :, -2].tolist() == [float(i == slot) for i in range(history.shape[1])]


def test_a_scan_of_an_earlier_visit_is_not_marked(monkeypatch, tmp_path) -> None:
    objective = _visiting(monkeypatch, tmp_path, 2, redo=True)
    roll = objective.rollout(PATIENTS, [None] * 2, generator_from_seed(1), sample=True)
    slots = objective.env.history_slots
    marks = roll.history[..., -3] * roll.alive[..., None]
    assert roll.history[:, :, slots:, -1].any() and not marks[:, :, slots:].any()
    assert torch.equal(marks[:, :, :slots].sum(-1), roll.alive)
