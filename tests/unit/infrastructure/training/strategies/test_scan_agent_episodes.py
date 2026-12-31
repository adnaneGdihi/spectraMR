"""A trained policy's episodes, written per person: simulated people are scored against the truth,
measured ones (synthetic HDF5 sessions here) only by the contrasts left out."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.scan_recorded import RecordedEnvironment
from spectramr.infrastructure.training.strategies.scan_agent_episodes import (
    EpisodeTrace,
    infer_blocker,
    report_recorded,
    report_simulated,
)
from spectramr.infrastructure.training.strategies.scan_agent_scoring import _generator, evaluate
from tests.unit.data._real_sessions import sessions_config, write_people
from tests.unit.infrastructure.training._scan_harness import agent_block
from tests.unit.infrastructure.training.strategies.test_scan_agent_universal import _objective

pytest.importorskip("spectramr_io.pulseq")

MENU = {
    "t1w": {"scan": {"tr_ms": 500, "te_ms": 18}},
    "flair": {"scan": {"family": "inversion_recovery", "tr_ms": 7500, "te_ms": 98, "ti_ms": 1655}},
    "pdw": {"scan": {"tr_ms": 4000, "te_ms": 15}},
}


def _real(tmp_path, rows, reader=None, **over) -> dict:
    config = sessions_config(write_people(tmp_path / "people", subjects=2))
    read = config.model_dump() | (reader or {})
    return {"real": {"reader": read, "rows": rows, "max_items": 2, **over}}


def _run(monkeypatch, tmp_path, episodes, **over):
    return _objective(
        monkeypatch, tmp_path / "out", menu=MENU, localiser="t1w",
        limits={"budget_s": 600}, episodes=episodes, **over,
    )  # fmt: skip


def test_a_measured_person_is_played_over_the_contrasts_they_have(monkeypatch, tmp_path) -> None:
    objective = _run(monkeypatch, tmp_path, _real(tmp_path, {"t1w": "T1", "flair": "FLAIR"}))
    report_recorded(objective, _generator)
    found = sorted((tmp_path / "out/scan_agent/episodes").glob("*.json"))
    assert len(found) == 2
    record = json.loads(found[0].read_text())
    assert record["simulated"] is False and record["research_use_only"]
    assert set(record["policies"]) == {"policy", "random", "fixed"}
    steps = record["policies"]["fixed"]
    assert [s["scans"] for s in steps][:2] == [["t1w"], ["flair"]]
    assert "error" not in steps[0]
    assert set(steps[0]["left_out_nmse"]) == {"FLAIR"} and steps[1]["left_out_nmse"] == {}
    assert 0 < steps[0]["left_out_nmse"]["FLAIR"] < 10 and steps[1]["seconds"] <= 600
    arrays = np.load(found[0].with_suffix(".npz"))
    assert arrays["fixed/t1"].shape[0] == len(steps)
    assert np.isfinite(arrays["policy/t2_log_std"]).all()


def test_a_kspace_reward_is_read_from_a_measured_person_too(monkeypatch, tmp_path) -> None:
    real = _real(tmp_path, {"t1w": "T1", "flair": "FLAIR"}, max_items=1)
    objective = _run(monkeypatch, tmp_path, real, reward={"kspace_weight": 1.0})
    found, rollout = [], type(objective).rollout
    monkeypatch.setattr(
        type(objective), "rollout", lambda *a, **k: found.append(rollout(*a, **k)) or found[-1]
    )
    report_recorded(objective, _generator)
    assert len(found) == 3
    assert all(torch.isfinite(roll.found["kspace_error"]).all() for roll in found)


def test_a_measured_scan_keeps_the_family_it_was_taken_with() -> None:
    env = object.__new__(RecordedEnvironment)
    rows = {n: SimpleNamespace(scan=SimpleNamespace(family="spin_echo")) for n in ("a", "b", "c")}
    env.menu = SimpleNamespace(rows=rows, names=list(rows), seconds={("p", i): 60.0 for i in range(3)})
    env.of, env.table = {0: 1, 2: 0}, [{"family": "gradient_echo"}, {}]
    episode = SimpleNamespace(takes=[[1, 0, 1]], presets=["p"])
    assert env.scans_of(episode) == [[("spin_echo", 60.0), ("spin_echo", 0.0), ("gradient_echo", 60.0)]]


def test_simulated_people_are_scored_against_the_truth(monkeypatch, tmp_path) -> None:
    objective = _run(monkeypatch, tmp_path, {})
    report_simulated(objective, [("test", "brain/tumour", 0)], ["nominal"], _generator)
    (path,) = (tmp_path / "out/scan_agent/episodes").glob("*.json")
    record = json.loads(path.read_text())
    steps = record["policies"]["random"]
    assert record["simulated"] and all(s["error"] >= 0 for s in steps)
    assert steps[0]["scans"] == ["t1w"]
    assert {s["scanner"] for s in steps} == {"nominal"}
    assert np.load(path.with_suffix(".npz"))["random/t1"].dtype == np.float32


@pytest.mark.parametrize(
    "over, match",
    [
        ({"rows": {"t1w": "T9"}}, "no contrast"),
        ({"rows": {"flair": "FLAIR"}}, "localiser"),
        ({"rows": {"t1w": "T1", "ghost": "FLAIR"}}, "not menu rows"),
    ],
)
def test_rows_that_name_nothing_are_refused(tmp_path, over, match) -> None:
    episodes = _real(tmp_path, over["rows"])
    with pytest.raises(ValidationError, match=match):
        agent_block(menu=MENU, localiser="t1w", episodes=episodes)


@pytest.mark.parametrize(
    "reader, match",
    [
        ({"coil_maps_contrast": "FLAIR"}, "has not scanned 'FLAIR'"),
        ({"test_sessions": ["a.json"]}, "not read"),
        ({"num_workers": 2}, "not read"),
    ],
)
def test_reader_settings_the_episodes_cannot_keep_are_refused(tmp_path, reader, match) -> None:
    episodes = _real(tmp_path, {"t1w": "T1", "flair": "FLAIR"}, reader)
    with pytest.raises(ValidationError, match=match):
        agent_block(menu=MENU, localiser="t1w", episodes=episodes)


def test_an_unknown_scanner_for_measured_people_is_refused(monkeypatch, tmp_path) -> None:
    with pytest.raises(ValueError, match="'ghost' is not one of"):
        _run(monkeypatch, tmp_path, _real(tmp_path, {"t1w": "T1"}, preset="ghost"))


def test_people_the_mapping_network_was_trained_on_are_refused(monkeypatch, tmp_path) -> None:
    objective = _run(monkeypatch, tmp_path, _real(tmp_path, {"t1w": "T1"}))
    asked = []

    def refuse(people, *, use):
        asked.extend(people)
        raise ValueError(use)

    objective.weights = SimpleNamespace(people=frozenset(), refuse_people=refuse)
    with pytest.raises(ValueError, match="played on"):
        report_recorded(objective, _generator)
    assert len(asked) == 2


def test_a_person_on_two_scanners_has_two_files(monkeypatch, tmp_path) -> None:
    objective = _run(monkeypatch, tmp_path, {})
    person = ("test", "brain/tumour", 0)
    report_simulated(objective, [person, person], ["nominal", "low"], _generator)
    names = {p.stem for p in (tmp_path / "out/scan_agent/episodes").glob("*.json")}
    assert names == {f"test_brain-tumour_0000_{p}" for p in ("nominal", "low")}


def test_the_scored_episodes_are_the_reported_ones(monkeypatch, tmp_path) -> None:
    objective = _run(monkeypatch, tmp_path, {})
    patients = [("test", "brain/tumour", 0)]
    presets: list[str | None] = ["nominal"]
    trace = EpisodeTrace(objective)
    evaluate(objective, patients, presets, trace)
    report_simulated(objective, patients, presets, _generator, trace)
    (path,) = (tmp_path / "out/scan_agent/episodes").glob("*.json")
    given = path.read_text()
    report_simulated(objective, patients, presets, _generator)
    assert path.read_text() == given


def test_free_settings_on_measured_people_are_refused(tmp_path) -> None:
    episodes = _real(tmp_path, {"t1w": "T1"})
    settings = {"families": {"spin_echo": {"tr_ms": [200, 900], "te_ms": [10, 40]}}}
    with pytest.raises(ValidationError, match="cannot"):
        agent_block(
            menu=MENU, localiser="t1w", actions="settings", settings=settings,
            baselines=["random"], episodes=episodes,
        )  # fmt: skip


def test_plain_infer_is_refused_for_a_scan_agent_arm() -> None:
    def config(agent):
        return SimpleNamespace(
            training=SimpleNamespace(multi_parameter=SimpleNamespace(scan_agent=agent))
        )

    assert "ignore" in str(infer_blocker(config(object())))
    assert infer_blocker(config(None)) is None


def test_a_config_without_a_training_block_has_no_blocker() -> None:
    assert infer_blocker(SimpleNamespace()) is None


def _further_rank(objective, monkeypatch, sharded: bool) -> list[int]:
    """Make ``objective`` rank 1 of 2; returns the list its rollouts are counted in."""
    loader = SimpleNamespace(shard_across_ranks=sharded)
    objective.strategy.config.validation = SimpleNamespace(loader=loader)
    for name, value in (("is_main_rank", False), ("get_rank", 1)):
        monkeypatch.setattr(RankUtility, name, staticmethod(lambda value=value: value))
    played, rollout = [], type(objective).rollout
    monkeypatch.setattr(
        type(objective), "rollout", lambda *a, **k: (played.append(1), rollout(*a, **k))[1]
    )
    return played


@pytest.mark.parametrize(
    "sharded, together, plays, writes",
    [(False, False, 0, 0), (True, False, 3, 1), (False, True, 3, 0)],
)
def test_a_further_rank_plays_what_it_writes_or_what_all_must_play(
    monkeypatch, tmp_path, sharded, together, plays, writes
) -> None:
    objective = _run(monkeypatch, tmp_path, {})
    played = _further_rank(objective, monkeypatch, sharded)
    objective.goes_on = lambda episode: not all(episode.done)  # no second process here
    objective.collective = together
    report_simulated(objective, [("test", "brain/tumour", 0)], ["nominal"], _generator)
    assert len(played) == plays
    assert len(list((tmp_path / "out").glob("scan_agent/episodes/*.json"))) == writes


@pytest.mark.parametrize("together, plays", [(False, 0), (True, 6)])
def test_rank_zero_alone_writes_the_measured_people(
    monkeypatch, tmp_path, together, plays
) -> None:
    objective = _run(monkeypatch, tmp_path, _real(tmp_path, {"t1w": "T1", "flair": "FLAIR"}))
    played = _further_rank(objective, monkeypatch, True)
    objective.goes_on = lambda episode: not all(episode.done)
    objective.collective = together
    report_recorded(objective, _generator)
    assert len(played) == plays
    assert not list((tmp_path / "out").glob("scan_agent/episodes/*.json"))
