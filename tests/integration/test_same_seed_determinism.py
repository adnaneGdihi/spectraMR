"""I7: two same-seed CPU runs match; a nondeterministic op only warns (characterization).

``seed_everything`` calls ``torch.use_deterministic_algorithms(True, warn_only=True)``, so a
nondeterministic op does NOT fail a run. Whether a determinism warning should fail it is an
open user decision (rule 4); this file pins today's behaviour and must be edited with that decision.
"""

import warnings

import pytest
import torch

from tests.fixtures.tiny_cpu_run import run_tiny, step_losses

pytestmark = pytest.mark.integration

N = 4


def test_two_runs_with_one_seed_have_equal_losses(tmp_path) -> None:
    run_tiny(tmp_path / "a", iterations=N, seed=7)
    run_tiny(tmp_path / "b", iterations=N, seed=7)
    a, b = step_losses(tmp_path / "a"), step_losses(tmp_path / "b")
    assert sorted(a) == list(range(1, N + 1))
    assert a == b


def test_a_different_seed_changes_the_losses(tmp_path) -> None:
    """Control: without it, equal losses could mean the seed is never read."""
    run_tiny(tmp_path / "a", iterations=N, seed=7)
    run_tiny(tmp_path / "b", iterations=N, seed=8)
    assert step_losses(tmp_path / "a") != step_losses(tmp_path / "b")


def test_deterministic_mode_only_warns_on_a_nondeterministic_op() -> None:
    from spectramr.accelerator import seed_everything

    seed_everything(0, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.zeros(4).put_(torch.tensor([0, 0]), torch.tensor([1.0, 2.0]))  # nondeterministic
    assert any("deterministic" in str(w.message) for w in caught)


def test_a_run_that_hits_a_nondeterministic_op_does_not_fail(tmp_path, monkeypatch) -> None:
    """Plant: every L1 loss call also runs ``put_``; the run still finishes N steps."""
    from spectramr.models.losses.computers.base import BaseLossComputer

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    stack = BaseLossComputer._stack_components

    def with_nondeterministic_op(self, *a, **k):
        torch.zeros(4).put_(torch.tensor([0, 0]), torch.tensor([1.0, 2.0]))
        return stack(self, *a, **k)

    monkeypatch.setattr(BaseLossComputer, "_stack_components", with_nondeterministic_op)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tiny(tmp_path / "plant", iterations=N, seed=7)
    assert sorted(step_losses(tmp_path / "plant")) == list(range(1, N + 1))
    assert any("put_" in str(w.message) for w in caught), "the plant never reached the op"


def test_strict_stops_a_run_that_hits_a_nondeterministic_op(tmp_path, monkeypatch) -> None:
    """``deterministic: strict`` through the production seeding route: the pipeline returns success=False."""
    from spectramr.core.execution_ledger import ExecutionLedger
    from spectramr.core.seeding import Determinism
    from spectramr.models.losses.computers.base import BaseLossComputer
    from spectramr.pipelines import run_training_pipeline
    from tests.fixtures.tiny_cpu_run import tiny_config

    stack = BaseLossComputer._stack_components

    def with_nondeterministic_op(self, *a, **k):
        torch.zeros(4).put_(torch.tensor([0, 0]), torch.tensor([1.0, 2.0]))
        return stack(self, *a, **k)

    monkeypatch.setattr(BaseLossComputer, "_stack_components", with_nondeterministic_op)
    saved = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    try:
        ExecutionLedger.begin_run()
        config = tiny_config(tmp_path / "raise", iterations=N, seed=7)
        config = config.model_copy(
            update={
                "training": config.training.model_copy(update={"deterministic": Determinism.STRICT})
            }
        )
        result = run_training_pipeline(config, device="cpu")
    finally:
        torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
    assert result["success"] is False
    assert result["error_type"] == "RuntimeError"
    assert "put_" in result["error"]
