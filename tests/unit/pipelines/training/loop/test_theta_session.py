"""SPEC-LIFECYCLE-001 D1/D10: the loop's theta-prior session (draw, hold, epoch log)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.infrastructure.physics.digital_twin.provider import KwargsTwinBuild, TwinProvider
from spectramr.infrastructure.physics.digital_twin.theta_log import ThetaCoverageError
from spectramr.pipelines.training.loop.theta_session import THETA_LOG_NAME, build_theta_session

_B0 = {
    "family": "uniform",
    "low": 1.0,
    "high": 2.0,
    "regimes": {"mild": (1.0, 1.5), "strong": (1.5, 2.0)},
}


def _config(prior: dict[str, Any] | None, **twin: Any) -> SimpleNamespace:
    dt = DigitalTwinConfig.model_validate(
        {"enabled": True, "enable_b0": True, "b0_strength": 0.5, "theta_prior": prior, **twin}
    )
    return SimpleNamespace(physics=SimpleNamespace(digital_twin=dt), run=SimpleNamespace(seed=3))


def _strategy() -> SimpleNamespace:
    provider = TwinProvider(KwargsTwinBuild({"enable_b0": True, "b0_strength": 0.5}), size=(8, 8))
    return SimpleNamespace(simulator=provider)


def _run(session: Any, iterations: range, steps_per_epoch: int) -> list[float]:
    held = []
    for iteration in iterations:
        with session.step(iteration, iteration // steps_per_epoch):
            held.append(session.provider.for_size((8, 8)).b0_strength)
    return held


def test_no_prior_builds_no_session_and_touches_no_rng(tmp_path: Path) -> None:
    torch.manual_seed(0)
    before = torch.get_rng_state()
    assert (
        build_theta_session(_config(None), _strategy(), steps_per_epoch=4, out_dir=tmp_path) is None
    )
    assert torch.equal(torch.get_rng_state(), before)
    assert not (tmp_path / THETA_LOG_NAME).exists()


def test_a_step_holds_the_twin_at_its_draw_and_restores_it(tmp_path: Path) -> None:
    strategy = _strategy()
    session = build_theta_session(
        _config({"axes": {"b0": _B0}}), strategy, steps_per_epoch=4, out_dir=tmp_path
    )
    torch.manual_seed(0)
    before = torch.get_rng_state()
    held = _run(session, range(1, 4), 4)
    assert torch.equal(torch.get_rng_state(), before)  # its own generator, never the global one
    assert all(0.5 <= value < 1.0 for value in held) and len(set(held)) == 3
    assert strategy.simulator.for_size((8, 8)).b0_strength == 0.5


def test_the_draw_is_a_function_of_seed_and_iteration_so_a_resume_redraws_it(
    tmp_path: Path,
) -> None:
    config = _config({"axes": {"b0": _B0}})
    whole = _run(
        build_theta_session(config, _strategy(), steps_per_epoch=4, out_dir=None), range(1, 9), 4
    )
    resumed = _run(
        build_theta_session(config, _strategy(), steps_per_epoch=4, out_dir=None), range(6, 9), 4
    )
    assert resumed == whole[5:]


def test_each_closed_epoch_writes_one_line_and_only_whole_epochs_are_complete(
    tmp_path: Path,
) -> None:
    session = build_theta_session(
        _config({"axes": {"b0": _B0}}), _strategy(), steps_per_epoch=4, out_dir=tmp_path
    )
    _run(session, range(6, 14), 4)  # resumed inside epoch 1, whole epoch 2, cut inside epoch 3
    session.finish()
    session.finish()  # idempotent
    lines = [json.loads(x) for x in (tmp_path / THETA_LOG_NAME).read_text().splitlines()]
    assert [(r["epoch"], r["partial"], r["n_rows"]) for r in lines] == [
        (1, True, 2),
        (2, False, 4),
        (3, True, 2),
    ]
    whole = lines[1]["axes"]["b0"]
    assert sum(whole["counts"]) == 4
    assert sum(cell["count"] for cell in whole["regimes"].values()) == 4
    assert lines[1]["analytic_mass"] == {"b0": {"mild": 0.5, "strong": 0.5}}


def test_a_starved_regime_stops_the_run_at_the_epoch_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spectramr.core import seeding

    # The first epoch of this plan leaves "rare" undrawn; the plan stream, not the config, fixes that.
    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=1))
    narrow = {**_B0, "regimes": {"rare": (1.0, 1.02), "rest": (1.02, 2.0)}}
    prior = {"axes": {"b0": narrow}, "min_regime_mass": 0.01}
    session = build_theta_session(_config(prior), _strategy(), steps_per_epoch=4, out_dir=tmp_path)
    with pytest.raises(ThetaCoverageError, match="b0/rare"):
        _run(session, range(1, 6), 4)
    (line,) = (tmp_path / THETA_LOG_NAME).read_text().splitlines()
    record = json.loads(line)
    assert record["starved"] == ["b0", "rare"] and record["n_rows"] == 3
    assert record["axes"]["b0"]["regimes"]["rare"]["count"] == 0


def test_a_prior_on_a_strategy_without_a_twin_or_an_invalid_prior_raises() -> None:
    config = _config({"axes": {"b0": _B0}})
    with pytest.raises(ValueError, match="holds no twin provider"):
        build_theta_session(config, SimpleNamespace(), steps_per_epoch=4, out_dir=None)
    bad = _config({"axes": {"gibbs": _B0}})
    with pytest.raises(ValueError, match="does not read gibbs"):
        build_theta_session(bad, _strategy(), steps_per_epoch=4, out_dir=None)


def test_regime_masses_go_to_the_scalar_writer(tmp_path: Path) -> None:
    seen: list[tuple[dict[str, float], int, str]] = []
    writer = SimpleNamespace(
        scalars=lambda values, step, prefix: seen.append((values, step, prefix))
    )
    session = build_theta_session(
        _config({"axes": {"b0": _B0}}),
        _strategy(),
        steps_per_epoch=4,
        out_dir=None,
        tb_writer=writer,
    )
    _run(session, range(1, 5), 4)
    ((values, step, prefix),) = seen
    assert (step, prefix) == (0, "theta_prior")
    assert set(values) == {"b0/mild_mass", "b0/strong_mass"}
    assert sum(values.values()) == pytest.approx(1.0)


def test_the_draw_comes_from_the_plan_not_the_config_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spectramr.core import seeding

    config = _config({"axes": {"b0": _B0}})  # run.seed=3 on the config is never read

    def held(master: int) -> list[float]:
        monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=master))
        session = build_theta_session(config, _strategy(), steps_per_epoch=4, out_dir=None)
        return _run(session, range(1, 4), 4)

    assert held(1) == held(1)
    assert held(1) != held(2)
