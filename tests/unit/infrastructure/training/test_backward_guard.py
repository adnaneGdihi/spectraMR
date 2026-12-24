"""Planted violations for the pre-backward autograd-graph guard (#1952).

Every test here plants a *shape* the guard claims to catch and asserts it turns
red, per non-negotiable 15: a gate is only a gate for the violation shape you
have watched it fail on. The shapes are:

1. a bare leaf reaching the executor (the ``_stack_components`` guard-return);
2. that leaf under a **no-op policy guard** (the DeepSpeed shape) -- proves the
   check is not delegated to a backend;
3. that leaf with a **live GradScaler** -- proves the check runs before
   ``scaler.scale()``, which would otherwise wrap it in a ``MulBackward``;
4. that leaf under **gradient accumulation** -- same argument for ``loss / N``;
5. a non-finite leaf -- proves the *existing* finite guard still reports first.

The control in each case is a grad-connected loss, which must pass untouched.
"""

from unittest.mock import MagicMock

import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.backward_guard import (
    ensure_backward_ready,
    refuse_warmup_dead_objective,
)
from spectramr.infrastructure.training.step_executor import StepExecutor
from tests.utils.weight_table_stub import weight_table


@pytest.fixture
def model():
    return torch.nn.Linear(4, 4)


@pytest.fixture
def optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.01)


@pytest.fixture
def amp_helper():
    helper = MagicMock()
    helper.device_type = "cpu"
    helper.enabled = False
    helper.scaler = None
    return helper


def _leaf() -> torch.Tensor:
    """The exact shape ``_stack_components`` returns when it has nothing to stack."""
    return torch.tensor(0.0, requires_grad=True)


def _connected(model: torch.nn.Module) -> torch.Tensor:
    return model(torch.ones(2, 4)).sum()


# ---------------------------------------------------------------------------
# The helper in isolation
# ---------------------------------------------------------------------------


class TestEnsureBackwardReady:
    def test_leaf_raises(self):
        with pytest.raises(RuntimeError, match="not connected to the autograd graph"):
            ensure_backward_ready(_leaf(), name="gen", global_step=7)

    def test_message_names_the_config_and_step(self):
        with pytest.raises(RuntimeError, match=r"'gen'.*step 7"):
            ensure_backward_ready(_leaf(), name="gen", global_step=7)

    def test_connected_loss_passes(self, model):
        ensure_backward_ready(_connected(model), name="gen", global_step=0)

    def test_requires_grad_false_is_also_a_leaf(self):
        """A ``requires_grad=False`` total has no ``grad_fn`` either.

        ``backward()`` would raise on it unaided, but the guard reports it
        earlier and with a message that names the cause.
        """
        with pytest.raises(RuntimeError, match="not connected to the autograd graph"):
            ensure_backward_ready(torch.tensor(0.0), name="gen", global_step=0)

    def test_scaling_a_leaf_hides_it(self):
        """Why the guard must run BEFORE ``scaler.scale(loss)``.

        Scaling is a multiply, so it gives the leaf a ``grad_fn`` -- a check
        placed after scaling is structurally blind to every shape above.
        """
        scaled = _leaf() * 65536.0
        assert scaled.grad_fn is not None
        ensure_backward_ready(scaled, name="gen", global_step=0)  # blind, by construction


# ---------------------------------------------------------------------------
# The executor seam
# ---------------------------------------------------------------------------


class TestExecutorRefusesASeveredGraph:
    def _run(self, executor, optimizer, model, closure):
        return executor.execute_step(
            [{"optimizer": optimizer, "closure": closure, "model": model, "name": "gen"}],
            epoch=0,
            global_step=0,
        )

    def test_leaf_loss_raises_at_the_executor(self, amp_helper, model, optimizer):
        policy = MagicMock(owns_gradient_accumulation=False)
        executor = StepExecutor(amp_helper=amp_helper, amp_policy=policy)
        with pytest.raises(RuntimeError, match="not connected to the autograd graph"):
            self._run(executor, optimizer, model, _leaf)
        assert not policy.backward_and_step.called

    def test_a_no_op_policy_guard_does_not_disable_it(self, amp_helper, model, optimizer):
        """The DeepSpeed shape.

        ``DeepSpeedStepPolicy.guard_loss`` is a full no-op -- legitimately, since
        DeepSpeed owns its own overflow detect and step skip. No backend can make
        a severed graph correct, so this check is never delegated.
        """
        policy = MagicMock(owns_gradient_accumulation=False)
        policy.guard_loss = MagicMock(return_value=None)  # accepts everything
        executor = StepExecutor(amp_helper=amp_helper, amp_policy=policy)
        with pytest.raises(RuntimeError, match="not connected to the autograd graph"):
            self._run(executor, optimizer, model, _leaf)
        policy.guard_loss.assert_called_once()  # the no-op guard DID run and passed it
        assert not policy.backward_and_step.called

    def test_leaf_raises_under_gradient_accumulation(self, amp_helper, model, optimizer):
        """``loss / N`` is a multiply too -- the guard must precede it."""
        policy = MagicMock(owns_gradient_accumulation=False)
        executor = StepExecutor(
            amp_helper=amp_helper, amp_policy=policy, gradient_accumulation_steps=2
        )
        with pytest.raises(RuntimeError, match="not connected to the autograd graph"):
            self._run(executor, optimizer, model, _leaf)
        assert not policy.backward_and_step.called

    def test_leaf_raises_with_a_mock_scaler_present(self, amp_helper, model, optimizer):
        amp_helper.scaler = MagicMock()
        policy = MagicMock(owns_gradient_accumulation=False)
        executor = StepExecutor(amp_helper=amp_helper, amp_policy=policy)
        with pytest.raises(RuntimeError, match="not connected to the autograd graph"):
            self._run(executor, optimizer, model, _leaf)
        assert not policy.backward_and_step.called

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="GradScaler needs CUDA")
    def test_leaf_raises_with_a_live_gradscaler(self, amp_helper, model, optimizer):
        """The same claim against a real ``torch.amp.GradScaler``, not a mock."""
        amp_helper.scaler = torch.amp.GradScaler("cuda")
        policy = MagicMock(owns_gradient_accumulation=False)
        executor = StepExecutor(amp_helper=amp_helper, amp_policy=policy)
        with pytest.raises(RuntimeError, match="not connected to the autograd graph"):
            self._run(executor, optimizer, model, _leaf)
        assert not policy.backward_and_step.called

    def test_connected_loss_still_reaches_backward(self, amp_helper, model, optimizer):
        policy = MagicMock(owns_gradient_accumulation=False)
        executor = StepExecutor(amp_helper=amp_helper, amp_policy=policy)
        result = self._run(executor, optimizer, model, lambda: _connected(model))
        assert policy.backward_and_step.called
        assert "gen_loss" in result


class TestGuardOrdering:
    """A loss that is both non-finite AND severed reports the finite failure.

    The numerically actionable message is the more useful one, and the finite
    guard is the established owner of it -- so the graph check runs after it.
    """

    def test_non_finite_leaf_reports_non_finite_first(self, amp_helper, model, optimizer):
        from spectramr.infrastructure.training.optimizers import AMPPolicy

        amp_helper.scaler = None
        policy = AMPPolicy(max_grad_norm=1.0, enable_gradient_clipping=False)
        policy.backward_and_step = MagicMock()  # type: ignore[method-assign]
        executor = StepExecutor(amp_helper=amp_helper, amp_policy=policy)
        with pytest.raises(RuntimeError, match="Non-finite loss"):
            executor.execute_step(
                [
                    {
                        "optimizer": optimizer,
                        "closure": lambda: torch.tensor(float("nan"), requires_grad=True),
                        "model": model,
                        "name": "gen",
                    }
                ],
                epoch=0,
                global_step=42,
            )
        assert not policy.backward_and_step.called


# ── the first step refuses a warm-up that leaves no objective ─────────────────────


def _inline_objective(weight: float) -> torch.Tensor:
    """What an inline strategy hands the executor: ``weight * l1``, graph-connected."""
    x = torch.ones(4, requires_grad=True)
    return weight * (x - 2.0).abs().mean()


def _executor_with(table) -> StepExecutor:
    executor = StepExecutor(amp_helper=MagicMock(), amp_policy=MagicMock(owns_gradient_accumulation=False))
    executor.warmup_table = table
    return executor


def _step(executor: StepExecutor, loss: torch.Tensor, global_step: int) -> None:
    model = torch.nn.Linear(1, 1)
    executor.execute_step(
        [
            {
                "optimizer": torch.optim.SGD(model.parameters(), lr=0.1),
                "closure": lambda: loss,
                "model": model,
                "name": "generator",
            }
        ],
        epoch=0,
        global_step=global_step,
    )


def test_a_sole_gated_l1_is_refused_at_the_first_step() -> None:
    """Red before the step-0 check: the run trained 1000 steps on ``0.0 * l1``."""
    executor = _executor_with(weight_table({"l1": 10.0}, window=1000, gated=["l1"]))
    loss = _inline_objective(0.0)
    assert loss.grad_fn is not None  # the backward guard cannot see this objective
    with pytest.raises(
        ConfigurationError, match=r"warm-up gate holds every live loss term \['l1'\]"
    ):
        _step(executor, loss, global_step=0)


def test_an_arm_with_an_ungated_term_trains() -> None:
    executor = _executor_with(weight_table({"l1": 10.0, "ssim": 0.1}, window=1000, gated=["l1"]))
    _step(executor, _inline_objective(0.0), global_step=0)


def test_an_objective_the_table_does_not_declare_trains() -> None:
    """A strategy's own term (a diffusion velocity loss) keeps the step-0 loss non-zero."""
    executor = _executor_with(weight_table({"l1": 10.0}, window=1000, gated=["l1"]))
    _step(executor, _inline_objective(0.0) + _inline_objective(1.0), global_step=0)


def test_only_the_first_step_is_checked() -> None:
    executor = _executor_with(weight_table({"l1": 10.0}, window=1000, gated=["l1"]))
    _step(executor, _inline_objective(1.0), global_step=0)
    _step(executor, _inline_objective(0.0), global_step=1)


def test_past_the_window_the_check_does_nothing() -> None:
    refuse_warmup_dead_objective(
        _inline_objective(0.0),
        weight_table({"l1": 10.0}, window=0, gated=["l1"]),
        name="generator",
        global_step=0,
    )
