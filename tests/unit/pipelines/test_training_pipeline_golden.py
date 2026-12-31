"""Characterisation golden for ``run_training_pipeline`` on tiny CPU runs.

Every exit path of the pipeline and of its training loop is recorded once, on dev, before
``pipelines/train.py`` and ``pipelines/training_loop.py`` are split. The stored JSON is the
proof that the split changed no control flow, rebinding or RNG order. Spies attach to function
objects (``tests/fixtures/training_pipeline_golden.py``), so this file does not name the module
that currently holds a function.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.fixtures.golden_compare import check_golden, golden_mismatch
from tests.fixtures.training_pipeline_golden import (
    Trace,
    collect_run_dir,
    family_function,
    run_length,
    scrub,
    spy_class_methods,
    spy_object,
    weights_digest,
)
from tests.unit.pipelines.test_training_loop import (
    _divergence_config,
    _nan_from,
    _StubScaler,
)

pytestmark = pytest.mark.filterwarnings("ignore")

GOLDEN = "training_pipeline"
_LONG_TRACE = 400
_VAL2 = {"schedule": {"interval_steps": 2}}
_CKPT = {"save_interval": 2}


class _FakeBudget:
    """Expires on its ``yield_after``-th check; plenty of time for validation otherwise."""

    margin_s = 1.0

    def __init__(self, yield_after: int) -> None:
        self.yield_after, self.calls = yield_after, 0
        self.deadline = time.time() + 1e6

    def expired(self, now: float | None = None) -> bool:
        self.calls += 1
        return self.calls >= self.yield_after

    def seconds_remaining(self, now: float | None = None) -> float:
        return 1e6


def _install_spies(monkeypatch: pytest.MonkeyPatch, trace: Trace, *, replace: dict | None = None):
    from spectramr.core import seed_libraries
    from spectramr.infrastructure.checkpointing.facade import CheckpointStore
    from spectramr.infrastructure.reporting import run_hook
    from spectramr.infrastructure.services.tensorboard_writer import TensorBoardWriter
    from spectramr.infrastructure.training.builders.director import TrainingEnvironmentDirector
    from spectramr.infrastructure.training.strategies.lifecycle import StrategyEpochHookDriver
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.infrastructure.validation import config_health_checker, strict_audit

    replace = replace or {}
    spy_object(
        monkeypatch,
        trace,
        seed_libraries.seed_libraries,
        "seed_libraries",
        rng="exit",
        detail=lambda plan, phase, **k: f"seed={plan.master},rank={plan.data_rank},phase={phase}",
    )
    spy_object(
        monkeypatch,
        trace,
        config_health_checker.validate_config_health,
        "validate_config_health",
        replace=replace.get("health"),
    )
    spy_object(
        monkeypatch,
        trace,
        strict_audit.strict_audit_refusal,
        "strict_audit_refusal",
        replace=replace.get("audit"),
        rng=False,
    )
    spy_object(
        monkeypatch,
        trace,
        run_hook.maybe_run_reporting,
        "reporting",
        replace=lambda *a, **k: None,
        rng=False,
    )
    for name in (
        "peek_validation_twin",
        "_validate_only_result",
        "_run_held_out_test_pass",
        "_run_validation",
    ):
        spy_object(
            monkeypatch, trace, family_function(name), name, rng=name == "peek_validation_twin"
        )
    spy_object(
        monkeypatch,
        trace,
        family_function("_maybe_run_calibration"),
        "calibration",
        replace=lambda *a, **k: None,
        rng=False,
    )
    spy_object(
        monkeypatch,
        trace,
        family_function("_execute_training_loop"),
        "execute_training_loop",
        replace=replace.get("loop"),
    )
    from spectramr import bootstrap
    from spectramr.core import parameter_free

    spy_object(monkeypatch, trace, bootstrap.build_container, "build_container", rng=False)

    spy_object(
        monkeypatch,
        trace,
        parameter_free.require_parameter_free_run,
        "require_parameter_free_run",
        replace=replace.get("parameter_free"),
        rng=False,
    )

    create = TrainingStrategyFactory.create_strategy

    def create_strategy(self: Any, env: Any, *a: Any, **k: Any) -> Any:
        trace.mark("create_strategy:enter", rng=True)
        trace.captured["env"] = env
        strategy = create(self, env, *a, **k)
        if "bind_residual" in replace:
            strategy.bind_residual_checkpoint = replace["bind_residual"]
        trace.mark("create_strategy:exit", rng=True)
        return strategy

    monkeypatch.setattr(TrainingStrategyFactory, "create_strategy", create_strategy)
    spy_class_methods(
        monkeypatch, trace, TrainingEnvironmentDirector, "director", ["build_environment"]
    )
    if "environment" in replace:
        monkeypatch.setattr(
            TrainingEnvironmentDirector, "build_environment", replace["environment"]
        )
    spy_class_methods(
        monkeypatch,
        trace,
        CheckpointStore,
        "checkpoint",
        ["save_step", "save_best", "resume", "best_weights"],
    )
    spy_class_methods(
        monkeypatch,
        trace,
        StrategyEpochHookDriver,
        "lifecycle",
        ["begin_epoch", "end_epoch", "begin_validation", "end_validation"],
    )
    spy_class_methods(monkeypatch, trace, TensorBoardWriter, "tb", ["text", "hparams"])


def _poison_deferred(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loss goes NaN with the backend's finite check deferred (the monitor's verdict path)."""
    from spectramr.infrastructure.training.backward_guard import ensure_backward_ready
    from spectramr.infrastructure.training.step_executor import StepExecutor
    from spectramr.models.losses.computers.base import BaseLossComputer

    monkeypatch.setattr(
        StepExecutor,
        "_guard_loss",
        lambda self, loss, *, name, global_step, **_: ensure_backward_ready(
            loss, name=name, global_step=global_step
        ),
    )
    stack = BaseLossComputer._stack_components
    monkeypatch.setattr(
        BaseLossComputer,
        "_stack_components",
        lambda self, *a, **k: stack(self, *a, **k) * float("nan"),
    )


def _stub_scaler(monkeypatch: pytest.MonkeyPatch) -> None:
    from spectramr.infrastructure.training.mixed_precision import MixedPrecisionIntegrationHelper

    init = MixedPrecisionIntegrationHelper.__init__

    def with_scaler(self: Any, *a: Any, **k: Any) -> None:
        init(self, *a, **k)
        self.scaler = _StubScaler()

    monkeypatch.setattr(MixedPrecisionIntegrationHelper, "__init__", with_scaler)


def _wall_clock(monkeypatch: pytest.MonkeyPatch, yield_after: int) -> None:
    from spectramr.core import wall_clock

    budget = _FakeBudget(yield_after)
    monkeypatch.setattr(wall_clock, "resolve_wall_clock_budget", lambda *a, **k: budget)
    for mod in __import__(
        "tests.fixtures.training_pipeline_golden", fromlist=["x"]
    ).family_modules():
        if hasattr(mod, "resolve_wall_clock_budget"):
            monkeypatch.setattr(mod, "resolve_wall_clock_budget", lambda *a, **k: budget)


def _raise(exc: Exception):
    def _do(*a: Any, **k: Any) -> Any:
        raise exc

    return _do


def _early_stopping(config: Any) -> Any:
    """``config`` with early stopping on: the second validation cannot beat the first by 1.0."""
    from spectramr.config.schemas.early_stopping import EarlyStoppingConfigSchema

    block = EarlyStoppingConfigSchema(enabled=True, patience=1, min_delta=1.0, metric="val_loss")
    return config.model_copy(update={"early_stopping": block})


def _config(tmp_path: Path, *, log_interval: int | None = None, **kw: Any):
    """The dummy-model run; debug snapshots off because they dominate the wall time."""
    logging = {"snapshots": {"enabled": False}}
    if log_interval:
        logging["intervals"] = {"log": log_interval}
    return _divergence_config(tmp_path, logging=logging, **kw)


def _fatal_report() -> Any:
    from spectramr.infrastructure.validation.config_health_checker import FATAL_HEALTH_CHECKS

    name = sorted(FATAL_HEALTH_CHECKS)[0]
    error = SimpleNamespace(check_name=name, message="planted fatal", fix_hint="planted hint")
    return SimpleNamespace(errors=[error], passed=False)


def _session(monkeypatch, *, replace=None, pre=None) -> Trace:
    """Spies and fault injection, installed once for every run of a case."""
    monkeypatch.delenv("SPECTRAMR_WALL_CLOCK_DEADLINE", raising=False)
    trace = Trace()
    _install_spies(monkeypatch, trace, replace=replace)
    if pre:
        pre(monkeypatch)
    return trace


def _go(trace: Trace, tmp_path, *, config=None, **run_kw) -> dict:
    """One ``run_training_pipeline`` call and everything it observably did."""
    from spectramr.core.execution_ledger import ExecutionLedger
    from spectramr.pipelines import run_training_pipeline

    ExecutionLedger.begin_run()  # the ledger is per process; a second build in one test needs it
    start = len(trace.events)
    config = config if config is not None else _config(tmp_path, validation=_VAL2)
    result = run_training_pipeline(config, device="cpu", **run_kw)
    env = trace.captured.get("env")
    generator = env.models.get("generator") if env is not None else None
    events = run_length(trace.events[start:])
    if len(events) > _LONG_TRACE:  # a 5000-step run: the head, then how often each event fired
        counts = dict(sorted(Counter(e.split(" x")[0] for e in trace.events[start:]).items()))
        events = {"head": events[:40], "counts": counts}
    return {
        "result": scrub(result, tmp_path),
        "trace": scrub(events, tmp_path),
        "run": collect_run_dir(tmp_path),
        "final_weights": weights_digest(generator) if generator is not None else None,
    }


def _run(monkeypatch, tmp_path, *, replace=None, pre=None, **kw) -> dict:
    return _go(_session(monkeypatch, replace=replace, pre=pre), tmp_path, **kw)


# --- one run ---------------------------------------------------------------------------------


def _normal(mp, tp):
    return _run(
        mp, tp, config=_config(tp, validation=_VAL2, checkpoint_enabled=True, checkpoint=_CKPT)
    )


def _early_stop(mp, tp):
    config = _config(tp, validation={"schedule": {"interval_steps": 1}}, max_iterations=6)
    return _run(mp, tp, config=_early_stopping(config))


def _diverged_deferred(mp, tp):
    return _run(mp, tp, pre=_poison_deferred)


def _diverged_raising(mp, tp):
    return _run(mp, tp, pre=lambda m: _nan_from(m, 3))


def _diverged_scaler(mp, tp):
    return _run(mp, tp, pre=lambda m: (_stub_scaler(m), _nan_from(m, 1)))


def _wall_clock_yield(mp, tp):
    config = _config(
        tp,
        validation=_VAL2,
        checkpoint_enabled=True,
        checkpoint=_CKPT,
        log_interval=1,
        max_iterations=6,
    )
    return _run(mp, tp, config=config, pre=lambda m: _wall_clock(m, 3))


def _validate_only(mp, tp):
    trace = _session(mp)
    first = _go(
        trace,
        tp,
        config=_config(
            tp, validation=_VAL2, checkpoint_enabled=True, checkpoint=_CKPT, max_iterations=2
        ),
    )
    second = _go(
        trace,
        tp,
        validate_only=True,
        resume_path="auto",
        config=_config(tp, validation=_VAL2, checkpoint_enabled=True, checkpoint=_CKPT),
    )
    return {"first": first, "second": second}


def _sanity(mp, tp):
    return _run(mp, tp, is_sanity_check=True)


def _loop_raises(mp, tp):
    return _run(mp, tp, replace={"loop": _raise(RuntimeError("planted loop failure"))})


# --- the six early exits ---------------------------------------------------------------------


def _halt_health(mp, tp):
    return _run(mp, tp, replace={"health": lambda config: _fatal_report()})


def _halt_audit(mp, tp):
    return _run(mp, tp, replace={"audit": lambda config, **k: "planted refusal"})


def _halt_environment(mp, tp):
    return _run(mp, tp, replace={"environment": _raise(RuntimeError("planted build failure"))})


def _halt_parameter_free(mp, tp):
    return _run(mp, tp, replace={"parameter_free": _raise(ValueError("planted parameter-free"))})


def _halt_resume(mp, tp):
    return _run(mp, tp, resume_path=str(tp / "no_such_checkpoint"))


def _halt_residual(mp, tp):
    from spectramr.domain.exceptions import ConfigurationError

    return _run(mp, tp, replace={"bind_residual": _raise(ConfigurationError("planted residual"))})


# --- two runs in one directory ---------------------------------------------------------------


def _resume(mp, tp):
    trace = _session(mp)
    first = _go(
        trace,
        tp,
        config=_config(
            tp, validation=_VAL2, checkpoint_enabled=True, checkpoint=_CKPT, max_iterations=2
        ),
    )
    second = _go(
        trace,
        tp,
        config=_config(
            tp, validation=_VAL2, checkpoint_enabled=True, checkpoint=_CKPT, max_iterations=4
        ),
        resume_path="auto",
    )
    return {"first": first, "second": second}


def _resume_after_early_stop(mp, tp):
    def config():
        return _early_stopping(
            _config(
                tp,
                validation={"schedule": {"interval_steps": 1}},
                max_iterations=6,
                checkpoint_enabled=True,
                checkpoint=_CKPT,
            )
        )

    trace = _session(mp)
    first = _go(trace, tp, config=config())
    second = _go(trace, tp, config=config(), resume_path="auto")
    return {"first": first, "second": second}


CASES = {
    "normal_finish": _normal,
    "early_stopping_break": _early_stop,
    "diverged_deferred_finite_check": _diverged_deferred,
    "diverged_raising_step": _diverged_raising,
    "diverged_scaler_verdict": _diverged_scaler,
    "wall_clock_yield": _wall_clock_yield,
    "validate_only": _validate_only,
    "sanity_mode": _sanity,
    "loop_raises": _loop_raises,
    "halt_health_fatal": _halt_health,
    "halt_strict_audit": _halt_audit,
    "halt_environment": _halt_environment,
    "halt_parameter_free": _halt_parameter_free,
    "halt_resume_failed": _halt_resume,
    "halt_residual_bind": _halt_residual,
    "resume_from_checkpoint": _resume,
    "resume_after_early_stop_empty_pbar": _resume_after_early_stop,
}


@pytest.fixture(autouse=True)
def _quiet_env(monkeypatch):
    monkeypatch.setenv("SPECTRAMR_SUPPRESS_CLINICAL_WARNING", "1")
    os.environ.pop("SPECTRAMR_WALL_CLOCK_DEADLINE", None)


@pytest.mark.parametrize("case", sorted(CASES))
def test_pipeline_case_matches_golden(case, monkeypatch, tmp_path):
    check_golden(f"{GOLDEN}/{case}.json", CASES[case](monkeypatch, tmp_path))


def test_the_golden_can_go_red(monkeypatch, tmp_path):
    """Rule 15: a perturbed outcome must fail the stored golden, or the golden is decoration."""
    actual = _normal(monkeypatch, tmp_path)
    assert not golden_mismatch(f"{GOLDEN}/normal_finish.json", actual)
    actual["trace"] = [e for e in actual["trace"] if not e.startswith("checkpoint.save_step")]
    assert golden_mismatch(f"{GOLDEN}/normal_finish.json", actual)
