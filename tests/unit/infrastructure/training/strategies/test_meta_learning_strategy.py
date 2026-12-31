"""Unit tests for Meta-Learning training strategy.

Tests meta-learning/few-shot adaptation capabilities.
"""

import inspect
from unittest.mock import MagicMock

import pytest

from tests.utils.config_block_stub import block_stub
import torch
import torch.nn as nn

from spectramr.infrastructure.training.strategies import (
    meta_learning_strategy as _mls,
)
from spectramr.config.schemas.training.meta_learning import MetaLearningConfig
from spectramr.infrastructure.training.strategies.meta_learning_strategy import (
    MetaLearningTrainingStrategy,
)
from tests.utils.weight_table_stub import weight_table


class MockConfig:
    """Mock config that returns numeric defaults and supports nested access."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __getattr__(self, name):
        # For lambda_* return 0.0 (loss weights)
        if name.startswith("lambda_"):
            return 0.0
        # For enable_* return False (feature flags)
        if name.startswith("enable_"):
            return False
        # For *_weight return 0.0 (regularization weights)
        if name.endswith("_weight"):
            return 0.0
        # For *_steps return 1 (gradient accumulation, etc.)
        if "steps" in name:
            return 1
        # For everything else, return a new MockConfig (supports infinite nesting)
        return MockConfig()

    def __gt__(self, other):
        """Support > comparison (always False for weight comparisons)."""
        return False

    def __lt__(self, other):
        """Support < comparison."""
        return False

    def __ge__(self, other):
        """Support >= comparison."""
        return False

    def __le__(self, other):
        """Support <= comparison."""
        return False

    def __eq__(self, other):
        """Support == comparison."""
        return other == 0 or other is False or other is None

    def __bool__(self):
        """Support boolean evaluation (False for disabled features)."""
        return False

    def __int__(self):
        """Support int() conversion (for gradient_accumulation_steps, etc.)."""
        return 1

    def __float__(self):
        """Support float() conversion."""
        return 0.0

    def __index__(self):
        """Support indexing operations."""
        return 1


class SimpleMetaLearner(nn.Module):
    """Minimal meta-learning model for testing.

    Implements ``adapt_to_domain`` so the strategy's meta-aware
    contract is satisfied; otherwise the strategy raises (audit B2 fix
    — silent fallback to standard training has been removed).
    """

    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # Accept and ignore meta-learning kwargs (``domain_id``,
        # ``adaptation_mode``) so the strategy's call sites don't fail
        # the kwarg-shape check.
        x = torch.relu(self.conv1(x))
        return self.conv2(x)

    def adapt_to_domain(self, *args, **kwargs) -> dict[str, float]:
        """No-op meta adaptation hook returning the stats shape the
        strategy expects (``{"final_loss": float, ...}``)."""
        return {"final_loss": 0.0}


class _NonMetaModel(nn.Module):
    """Minimal model WITHOUT ``adapt_to_domain`` to exercise the fail-loud path."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


@pytest.fixture
def mock_env() -> MagicMock:
    """Create mock training environment for meta-learning (NEW API - env only)."""
    env = MagicMock()
    env.device = torch.device("cpu")

    # Mock generator
    gen = SimpleMetaLearner()
    gen.eval()
    env.generator = gen
    env.models = {"generator": gen}

    # Config using MockConfig
    config = MockConfig()

    config.training = MockConfig(
        training_mode="meta_learning",
        log_interval=100,
        meta_learning=MetaLearningConfig(num_inner_steps=5, inner_lr=1e-2),
    )

    # The SHARED stub. Production reads `optimization.gradient.clip.method`
    # (standard_optimizer_stepper.py:30, `method not in _valid_clip`), and a
    # bare MockConfig fabricates a fresh MockConfig for `gradient` -- which is
    # unhashable, so the membership test raises rather than the value being
    # wrong. block_stub routes the flat legacy kwargs from RENAMES.
    config.optimization = block_stub(
        "optimization",
        use_amp=False,
        enable_gradient_clipping=False,
        learning_rate=1e-3,
        gradient_clip_method="norm",
        gradient_clip_value=1.0,
    )

    config.objectives = MockConfig()
    config.objectives.reconstruction = MockConfig(lambda_l1=1.0)

    config.losses = MockConfig()
    config.losses.reconstruction = MockConfig(enable_l1=False, lambda_l1=0.0)

    config.model = MockConfig(model_type="meta_learning", domain="image")
    config.physics = MockConfig()
    config.physics.kspace = MockConfig(enable_kspace_recon=False)
    # `logging.log_interval` folded to `logging.intervals.log`, which the
    # training loop reads in a modulo -- a fabricated MockConfig there is a
    # TypeError, not a wrong interval.
    config.logging = block_stub("logging", log_interval=10)

    env.config = config
    env.model_type = "meta_learning"
    env.losses = {"l1": nn.L1Loss()}

    return env


class TestMetaLearningStrategyInitialization:
    """Test meta-learning strategy initialization."""

    def test_initialization_success(self, mock_env):
        """Test successful initialization."""
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})

        assert strategy is not None
        assert strategy.env == mock_env

    def test_requires_meta_config(self, mock_env):
        """Test that meta-learning requires specific config."""
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})

        # Verify meta-learning config
        assert hasattr(strategy.env.config.training, "meta_learning")
        assert hasattr(strategy.env.config.training.meta_learning, "num_inner_steps")
        assert strategy.env.config.training.meta_learning.num_inner_steps > 0


class TestMetaLearningLossComputation:
    """Test meta-learning loss computation."""

    def test_compute_losses_returns_dict(self, mock_env):
        """Test that _compute_losses_impl returns dict of losses."""
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})

        # Create support and query batches
        batch_size = 4
        input_batch = torch.randn(batch_size, 1, 32, 32)
        target_batch = torch.randn(batch_size, 1, 32, 32)

        # Compute losses
        losses = strategy._compute_losses_impl(
            input_batch=input_batch, target_batch=target_batch, epoch=0
        )

        # Verify structure
        assert isinstance(losses, dict)
        assert "g_total_loss" in losses
        assert isinstance(losses["g_total_loss"], torch.Tensor)


class TestMetaLearningAdaptation:
    """Test meta-learning adaptation mechanics."""

    def test_inner_loop_steps_configured(self, mock_env):
        """Test that inner adaptation steps are configured."""
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})

        num_inner_steps = strategy.env.config.training.meta_learning.num_inner_steps
        assert num_inner_steps > 0
        assert isinstance(num_inner_steps, int)

    def test_meta_hyperparams_read_training_meta_learning(self, mock_env):
        """The typed ``training.meta_learning`` block is the only home read."""
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})
        strategy.env.config = MockConfig(
            model=MockConfig(model_kwargs={}, adaptation_config=None),
            training=MockConfig(
                meta_learning=MetaLearningConfig(inner_lr=0.05, num_inner_steps=3, first_order=True)
            ),
        )

        assert strategy._meta_hyperparams() == (0.05, 3, True)

    def test_meta_hyperparams_default_when_block_absent(self, mock_env):
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})
        strategy.env.config = MockConfig(
            model=MockConfig(model_kwargs={}, adaptation_config=None),
            training=MockConfig(meta_learning=None),
        )

        assert strategy._meta_hyperparams() == (0.01, 1, False)

    @pytest.mark.parametrize("key", ["meta_lr_inner", "inner_steps", "adaptation_lr", "first_order"])
    def test_model_level_alias_spelling_is_refused(self, mock_env, key):
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})
        strategy.env.config = MockConfig(
            model=MockConfig(model_kwargs={key: 3}),
            training=MockConfig(meta_learning=None),
        )

        with pytest.raises(ValueError, match=key):
            strategy._meta_hyperparams()

    def test_model_adaptation_config_is_refused(self, mock_env):
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})
        strategy.env.config = MockConfig(
            model=MockConfig(model_kwargs={}, adaptation_config={"adaptation_lr": 0.1}),
            training=MockConfig(meta_learning=None),
        )

        with pytest.raises(ValueError, match="adaptation_config"):
            strategy._meta_hyperparams()

    def test_training_meta_spelling_fails_at_load(self):
        from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

        with pytest.raises(ValueError, match=r"training\.meta_learning"):
            TrainingStrategyConfigSchema(meta={"first_order": True})

    def test_typo_under_meta_learning_fails_at_load(self):
        from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

        with pytest.raises(ValueError, match="inner_learning_rate"):
            TrainingStrategyConfigSchema(meta_learning={"inner_learning_rate": 0.1})


class TestMetaLearningFailLoud:
    """Regression tests for the audit-B2 fail-loud behaviour."""

    def test_runs_on_plain_model_via_functional_call(self, mock_env):
        """A model WITHOUT ``adapt_to_domain`` now trains via the functional_call
        MAML — no TypeError, and the meta loss carries gradient to the base
        params. (Replaces the old fail-loud-on-missing-adapt_to_domain contract:
        NO registered model implements adapt_to_domain, so requiring it made the
        whole paradigm untrainable — 2026-05-31 audit.)"""
        mock_env.generator = _NonMetaModel()
        mock_env.models = {"generator": mock_env.generator}

        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})
        out = strategy._compute_losses_impl(
            input_batch=torch.randn(4, 1, 8, 8),
            target_batch=torch.randn(4, 1, 8, 8),
            epoch=0,
        )
        assert isinstance(out, dict)
        assert out["g_total_loss"].requires_grad

    def test_a_mask_taking_model_without_a_mask_raises(self, mock_env):
        """No fabricated all-ones mask: a forward that takes ``mask`` needs the real one."""

        class _MaskModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(1))

            def forward(self, x, mask):
                return x * self.w * mask

        class _Wrapper(torch.nn.Module):  # DDP-like: forward(*args, **kwargs) hides ``mask``
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, *args, **kwargs):
                return self.module(*args, **kwargs)

        from spectramr.data.batch_types import BatchAdapter

        mock_env.generator = _Wrapper(_MaskModel())
        mock_env.models = {"generator": mock_env.generator}
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})
        x = torch.randn(4, 1, 8, 8)
        bare = BatchAdapter.from_dict({"input": x, "target": x})
        with pytest.raises(ValueError, match="sampling mask"):
            strategy._compute_losses_impl(input_batch=x, target_batch=x, epoch=0, batch=bare)
        batch = BatchAdapter.from_dict({"input": x, "target": x, "mask": torch.ones_like(x)})
        out = strategy._compute_losses_impl(input_batch=x, target_batch=x, epoch=0, batch=batch)
        assert out["g_total_loss"].requires_grad

    def test_a_frozen_parameter_is_left_alone_and_the_rest_adapt(self, mock_env):
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1), torch.nn.Conv2d(2, 1, 1))
        model[0].requires_grad_(False)
        mock_env.generator = model
        mock_env.models = {"generator": model}
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})
        out = strategy._compute_losses_impl(
            input_batch=torch.randn(4, 1, 8, 8), target_batch=torch.randn(4, 1, 8, 8), epoch=0
        )
        out["g_total_loss"].backward()
        assert model[0].weight.grad is None and model[1].weight.grad is not None
        assert out["g_total_loss"].isfinite()

    def test_raises_on_batch_size_one(self, mock_env):
        """batch_size < 2 cannot be split into support/query — must raise."""
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})
        with pytest.raises(ValueError, match="batch_size >= 2"):
            strategy._compute_losses_impl(
                input_batch=torch.randn(1, 1, 8, 8),
                target_batch=torch.randn(1, 1, 8, 8),
                epoch=0,
            )

class TestNoStandardStepFallback:
    """Regression: the meta-learning strategy must NOT carry a
    `_standard_step` fallback method (CLAUDE.md pitfall #9 -- no silent
    fallbacks). The real path is `_compute_losses_impl` (the MAML inner/outer
    loop); a `_standard_step` shim would let the strategy silently degrade to
    plain reconstruction. This test fails on the pre-fix code (where
    `_standard_step` was defined) and passes once it is removed.
    """

    @staticmethod
    def _strategy_class():
        classes = [
            obj
            for _, obj in inspect.getmembers(_mls, inspect.isclass)
            if obj.__module__ == _mls.__name__
        ]
        assert len(classes) == 1, (
            "expected exactly one strategy class in meta_learning_strategy"
        )
        return classes[0]

    def test_standard_step_fallback_removed(self):
        """No `_standard_step` attribute anywhere on the class/MRO."""
        cls = self._strategy_class()
        assert not hasattr(cls, "_standard_step"), (
            "meta-learning strategy must not expose a `_standard_step` "
            "fallback (forbidden silent-degradation path, pitfall #9)"
        )

    def test_real_loss_path_present(self):
        """The canonical loss-path methods remain wired after the dead
        fallback was removed (`_forward` is a local closure inside
        `_compute_losses_impl`, so it is intentionally NOT a class attr)."""
        cls = self._strategy_class()
        assert hasattr(cls, "_compute_losses_impl")
        assert hasattr(cls, "_inner_loss")
        assert hasattr(cls, "_meta_hyperparams")


class TestMetaLearningUnwrapsWrapper:
    def test_functional_call_targets_the_unwrapped_module(self, mock_env):
        class _Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(1))

            def forward(self, x):
                return x * self.w

        class _DDPLike(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, *args, **kwargs):
                raise AssertionError("the wrapper forward must not run under functional_call")

        mock_env.generator = _DDPLike(_Inner())
        mock_env.models = {"generator": mock_env.generator}
        strategy = MetaLearningTrainingStrategy(env=mock_env)
        strategy._loss_weight_table = weight_table({"l1": 1.0})
        x = torch.randn(4, 1, 8, 8)
        out = strategy._compute_losses_impl(input_batch=x, target_batch=x, epoch=0)
        assert out["g_total_loss"].requires_grad


@pytest.mark.parametrize(
    ("backend", "zero_stage"), [("ddp", None), ("dp", None), ("fsdp", None), ("deepspeed", 2)]
)
def test_meta_learning_is_refused_under_every_parallel_backend(backend, zero_stage) -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.distributed.strategy_compat import check_strategy_for_parallel

    parallel = SimpleNamespace(
        strategy=backend, deepspeed=SimpleNamespace(zero_stage=zero_stage), mesh=None
    )
    verdict = check_strategy_for_parallel(
        SimpleNamespace(parallel=parallel), MetaLearningTrainingStrategy
    )
    assert verdict.refused, verdict.message
    assert not check_strategy_for_parallel(
        SimpleNamespace(parallel=None), MetaLearningTrainingStrategy
    ).refused
