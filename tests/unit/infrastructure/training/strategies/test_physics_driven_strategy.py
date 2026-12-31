"""Unit tests for PhysicsDrivenTrainingStrategy."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.physics_driven_strategy import (
    PhysicsDrivenTrainingStrategy,
)
from tests.unit.infrastructure.training.strategies._shared_step_stub import shared_step_stub


@pytest.fixture
def mock_env():
    """Create a mock training environment (NEW API - env only)."""
    env = MagicMock()
    env.device = torch.device("cpu")

    gen = MagicMock()
    gen.return_value = torch.randn(2, 1, 64, 64)
    gen.training = True
    gen.train = MagicMock()
    env.generator = gen
    env.models = {"generator": gen}

    # Mock config
    env.config = MagicMock()
    env.config.physics.b0_simulation.enabled = True
    env.config.physics.b0_simulation.probability = 1.0
    env.config.physics.b0_simulation.max_hz = 100.0
    env.config.physics.b0_simulation.style = "smooth"
    env.config.physics.field_strength = 3.0
    env.config.physics.pinn.enabled = False
    env.config.physics.data_consistency.enabled = True
    env.config.physics.data_consistency.method = "hard"
    env.config.physics.data_consistency.train_noise_level = 0.01
    env.config.physics.data_consistency.eval_noise_level = 0.005
    env.config.physics.data_consistency.noise_type = "gaussian"

    env.config.losses.reconstruction.lambda_l1 = 1.0  # Base recon loss
    env.config.losses.reconstruction.warmup_iterations = 0
    env.config.losses.physics.lambda_bloch_residual = 0.5
    env.config.optimization.optimizer.learning_rate = 1e-4
    env.config.optimization.gradient.clip.enabled = False
    # mixed_precision.py validates amp_dtype; a bare MagicMock fails it
    env.config.optimization.precision.dtype = "float32"
    # schema defaults; bare MagicMock fails StandardOptimizerStepper's raise-on-unknown
    env.config.optimization.gradient.clip.method = "norm"
    env.config.optimization.gradient.clip.value = 1.0
    env.config.optimization.gradient.activation_offload = "none"
    # metrics_mixin.py:988 compares these against ints; a bare MagicMock raises
    # TypeError before _compute_losses_impl ever reaches the Bloch branch, which
    # is what made test_compute_losses_impl_structure red without ever exercising
    # the loss it names.
    env.config.metrics.train_metric_interval = 0
    env.config.training.max_iterations = 0
    env.config.model.model_type = "physics_driven"
    env.config.model.target_domain = "image"
    env.config.model.conditioning = None  # the schema default; a MagicMock reads as declared
    env.model_type = "physics_driven"

    return env


@pytest.fixture
def strategy(mock_env):
    """Instantiate PhysicsDrivenTrainingStrategy (NEW API - env only)."""
    with patch("spectramr.infrastructure.physics.field_simulation.B0MapSimulator") as MockSim:
        MockSim.return_value.generate_batch.return_value = torch.randn(2, 1, 64, 64)
        MockSim.return_value.max_hz = 100.0
        strategy = PhysicsDrivenTrainingStrategy(
            env=mock_env, logging_service=MagicMock()
        )
        return strategy


def test_initialization(strategy):
    """Test initialization and component setup."""
    assert strategy is not None
    assert strategy._b0_simulator is not None
    assert strategy._field_strength == 3.0


def test_synthesize_b0_map(strategy, mock_env):
    """Test on-the-fly B0 map synthesis."""
    b0_map = strategy.synthesize_b0_map(2, (64, 64), torch.device("cpu"))
    assert b0_map is not None
    assert b0_map.shape == (2, 1, 64, 64)

    # Test disable via probability
    mock_env.config.physics.b0_simulation.probability = 0.0
    with patch("torch.rand", return_value=torch.tensor(0.9)):  # > 0.0
        b0_map = strategy.synthesize_b0_map(2, (64, 64), torch.device("cpu"))
        assert b0_map is None


def test_compute_losses_impl_structure(strategy, mock_env):
    """Test _compute_losses_impl with Bloch residual."""
    input_batch = torch.randn(2, 3, 64, 64)
    target_batch = torch.randn(2, 3, 64, 64)

    # Mock generator returning M_pred in 5D [B, T, 3, H, W]
    # For this test, we make it 5D to trigger the Bloch loss logic
    mock_env.generator.return_value = torch.randn(2, 5, 3, 64, 64)

    # We also need to update target_batch to match if the loss computer expects it
    # Actually, ReconstructionTrainingStrategy will call generator again
    target_batch_5d = torch.randn(2, 5, 3, 64, 64)

    # Mock batch with T1, T2 maps
    full_batch = {
        "T1": torch.randn(2, 1, 64, 64),
        "T2": torch.randn(2, 1, 64, 64),
        "PD": torch.randn(2, 1, 64, 64),
    }

    strategy.dc_layer = None  # a loss-composition test: no mask / measured_kspace in the batch
    with patch.object(type(strategy), "_build_bloch_loss", return_value=lambda *a: torch.tensor(0.5)):

        losses = strategy._compute_losses_impl(
            input_batch, target_batch_5d, epoch=0, batch=full_batch
        )

        assert "g_total_loss" in losses
        assert "bloch_loss" in losses
        assert float(losses["bloch_loss"]) == 0.5


def test_generate_predictions_fp32_enforcement(strategy, mock_env):
    """Test FP32 enforcement during generation."""
    lr_image = torch.randn(2, 1, 64, 64, dtype=torch.float16)  # FP16 input
    forward_kwargs = {}
    batch_context = {"use_dc": False}

    # Since generator is already a MagicMock, we can just check its call
    strategy._generate_predictions(lr_image, forward_kwargs, batch_context)

    # Check that generator was called with float32
    args, kwargs = mock_env.generator.call_args
    assert args[0].dtype == torch.float32


def test_generate_predictions_wires_b0_map(strategy, mock_env):
    """F2: physics.b0_simulation.enabled now feeds a synthesised b0_map into the
    forward call. Previously ``synthesize_b0_map`` had zero callers — the enabled
    simulator produced nothing (facade, pitfall #16)."""
    lr_image = torch.randn(2, 1, 64, 64)
    strategy._generate_predictions(lr_image, {}, {"use_dc": False})
    _, kwargs = mock_env.generator.call_args
    assert "b0_map" in kwargs  # off-resonance field offered to the forward model
    assert kwargs["b0_map"].shape == (2, 1, 64, 64)


def test_generate_predictions_no_b0_map_when_simulator_absent(strategy, mock_env):
    """With no simulator (b0_simulation disabled), no b0_map is injected."""
    strategy._b0_simulator = None
    strategy._generate_predictions(torch.randn(2, 1, 64, 64), {}, {"use_dc": False})
    _, kwargs = mock_env.generator.call_args
    assert "b0_map" not in kwargs


# ---------------------------------------------------------------------------
# The Bloch-residual weight is resolved through the loss-weight SSOT, not by
# reading ``config.losses.physics.lambda_bloch_residual`` directly (#1918).
#
# The direct read was wrong in BOTH directions, so these use REAL schema objects
# rather than a MagicMock: the whole point is what the schema's own defaults and
# its declarative surface resolve to, and a mock would simply return whatever the
# test told it to (the fixture above is fine for the agreeing case, because
# ``build_loss_weight_table`` really does read ``losses.physics`` off it).
# ---------------------------------------------------------------------------


def _losses(**kw):
    """A real LossConfigSchema — never a mock, see the note above."""
    from spectramr.config.schemas.loss import LossConfigSchema

    return LossConfigSchema(**kw)


def _bloch_ran(strategy, mock_env) -> tuple[bool, float]:
    """Drive ``_compute_losses_impl`` and report whether the Bloch term fired.

    The parent ``ReconstructionTrainingStrategy._compute_losses_impl`` is stubbed:
    with a real ``LossConfigSchema`` it raises "All declared losses failed to
    compute" against this file's mocked ``env.losses``, which would mask the branch
    under test. Stubbing it leaves the Bloch weight resolution itself untouched --
    that is the code these tests exist to pin -- and supplies the
    ``_last_prediction`` the real parent would have stashed.
    """
    pred = torch.randn(2, 5, 3, 64, 64, requires_grad=True)
    strategy._last_prediction = pred
    batch = {
        "T1": torch.randn(2, 1, 64, 64),
        "T2": torch.randn(2, 1, 64, 64),
        "PD": torch.randn(2, 1, 64, 64),
    }
    with (
        patch(
            "spectramr.infrastructure.training.strategies.reconstruction."
            "ReconstructionTrainingStrategy._compute_losses_impl",
            shared_step_stub(
                lambda self, **kw: {"g_total_loss": torch.zeros((), requires_grad=True)}
            ),
        ),
        patch.object(
            type(strategy), "_build_bloch_loss", return_value=lambda *a: torch.tensor(0.5)
        ),
    ):
        losses = strategy._compute_losses_impl(
            torch.randn(2, 3, 64, 64), torch.randn(2, 5, 3, 64, 64), epoch=0, batch=batch
        )
    return "bloch_loss" in losses, float(losses.get("bloch_loss", 0.0))


def test_bloch_weight_read_from_declarative_list_when_no_physics_block(strategy, mock_env):
    """An arm on the domain-list paradigm still gets its Bloch residual computed.

    ``losses.physics`` is None when the arm declares its losses by domain, so the
    old ``if self.config.losses.physics:`` guard short-circuited and the term was
    silently skipped at whatever weight the rest of the system was applying.
    """
    from spectramr.config.schemas.loss import LossComponentConfig

    mock_env.config.losses = _losses(
        physics=None,
        policy={"output_domain": "kspace"},
        kspace_losses=[LossComponentConfig(name="bloch_residual", weight=0.7, enabled=True)],
    )
    assert mock_env.config.losses.physics is None  # the shape that used to skip

    ran, value = _bloch_ran(strategy, mock_env)
    assert ran, "bloch_residual declared on kspace_losses but the term never ran"
    assert value == pytest.approx(0.5)


def test_bloch_does_not_run_on_the_schema_default_lambda(strategy, mock_env):
    """``lambda_bloch_residual`` DEFAULTS to 1.0 while ``enable_*`` defaults to False.

    Reading the lambda directly therefore saw ``1.0 > 0`` and ran a physics loss on
    every arm that never mentions the term. The SSOT honours the enable flag.
    """
    from spectramr.config.schemas.loss import PhysicsLossesConfig

    defaults = PhysicsLossesConfig()
    assert defaults.lambda_bloch_residual == 1.0, "premise: the lambda default is non-zero"
    assert defaults.enable_bloch_residual is False, "premise: the term is off by default"

    mock_env.config.losses = _losses(physics=defaults)
    ran, _ = _bloch_ran(strategy, mock_env)
    assert not ran, "bloch ran off the defaulted lambda despite enable_bloch_residual=False"


def test_bloch_runs_when_the_lambda_surface_declares_it(strategy, mock_env):
    """Regression pin: the classic category-block declaration is unchanged."""
    from spectramr.config.schemas.loss import PhysicsLossesConfig

    mock_env.config.losses = _losses(
        physics=PhysicsLossesConfig(lambda_bloch_residual=0.5, enable_bloch_residual=True)
    )
    ran, value = _bloch_ran(strategy, mock_env)
    assert ran
    assert value == pytest.approx(0.5)


def test_a_lattice_generator_keeps_the_grid_path(strategy):
    """Only a generator declaring node_source='trajectory' gets the off-grid path."""
    assert strategy._offgrid_path is None
    assert strategy.validation_batch_context(torch.zeros(1), torch.zeros(1), None) is None


class _UnitResidual(torch.nn.Module):
    """A PDE whose residual is 1 everywhere: the unweighted PINN term is exactly 1.0."""

    def compute_residual(self, u, coords):
        return torch.ones_like(u)


def test_a_pinn_step_runs_and_stacks_the_declared_weight_once(mock_env):
    """All ten PINN arms raised 'declared nowhere' here at step 0."""
    mock_env.config.physics.pinn.enabled = True
    mock_env.config.physics.pinn.pde_type = "wave_equation"
    mock_env.config.losses.image_losses = [{"name": "pinn", "weight": 0.1}]
    mock_env.config.losses.physics.lambda_bloch_residual = 0.0
    with (
        patch("spectramr.infrastructure.physics.field_simulation.B0MapSimulator") as sim,
        patch("spectramr.infrastructure.physics.pinn.get_pde", return_value=_UnitResidual()),
    ):
        sim.return_value.generate_batch.return_value = torch.randn(2, 1, 64, 64)
        sim.return_value.max_hz = 100.0
        strategy = PhysicsDrivenTrainingStrategy(env=mock_env, logging_service=MagicMock())
    strategy.dc_layer = None  # a loss-composition test: no mask / measured_kspace in the batch
    assert strategy.pinn_module.weight == 1.0
    applied = strategy.loss_computer._get_loss_weight("pinn", 0, iteration=0)

    losses = strategy._compute_losses_impl(
        torch.randn(2, 1, 64, 64), torch.randn(2, 1, 64, 64), epoch=0
    )

    assert float(losses["pinn"]) == pytest.approx(1.0)
    assert applied == pytest.approx(0.1)


def test_validation_offers_the_paired_target_like_training(strategy, mock_env):
    """B2-5: validation gives a target-consuming generator the same ``target=`` kwarg."""

    class _Paired(torch.nn.Module):
        def forward(self, moving, target=None, **kwargs):
            return moving

    class _Absorbs(torch.nn.Module):
        def forward(self, x, **kwargs):
            return x

    hr = torch.randn(2, 1, 8, 8)
    kwargs: dict = {}
    mock_env.generator = _Paired()
    strategy._offer_forward_kwargs(torch.randn(2, 1, 8, 8), kwargs, {"hr": hr})
    assert kwargs["target"] is hr

    # A forward that only absorbs it never reads it, and a whole-slice target blocks windowing.
    kwargs = {}
    mock_env.generator = _Absorbs()
    strategy._offer_forward_kwargs(torch.randn(2, 1, 8, 8), kwargs, {"hr": hr})
    assert kwargs == {}


def test_a_generator_rejecting_b0_map_raises_instead_of_dropping_it(strategy, mock_env):
    """B2-6: the kwarg-strip retry may not silently drop a declared B0 simulation."""

    class _Gen(torch.nn.Module):
        def forward(self, x, target=None):
            return x

    mock_env.generator = _Gen()
    with pytest.raises(TypeError, match="b0_simulation"):
        strategy._generate_predictions(torch.randn(2, 1, 8, 8), {}, {"use_dc": False})


def test_validation_step_delivers_the_prepared_target_to_a_target_consuming_generator(strategy, mock_env):
    """Item 22: b0_estimator raises without ``target=``; validation_step itself must offer it."""
    seen = {}

    class _NeedsTarget(torch.nn.Module):
        def forward(self, moving, target=None, **kwargs):
            if target is None:
                raise ValueError("requires paired (moving_64mT, fixed_3T)")
            seen["target"] = target
            return moving + 0 * target

    mock_env.generator = _NeedsTarget()
    mock_env.config.validation.scoring.recorrupted_inference = None
    mock_env.config.model.conditioning = None
    mock_env.config.model.model_domain = "image"
    mock_env.config.validation.transform = None
    mock_env.config.validation.scoring.output_transform = None
    mock_env.config.validation.output_transform = None
    mock_env.config.validation.loader.chunk_size = None
    mock_env.config.validation.scoring.coil_manifold_projection = None
    mock_env.config.validation.scoring.coil_support_metrics = False
    mock_env.config.validation.scoring.test_time_optimization = None  # else a MagicMock objective
    strategy._validation_computer = MagicMock(compute=lambda *a, **k: {"psnr": torch.tensor(1.0)})
    mock_env.config.training.tall_sr = None
    # The Bloch objective needs a T1/T2 batch; this test is about target delivery to the forward.
    strategy._compute_losses = lambda *a, **k: ({"g_total_loss": torch.tensor(0.0)}, {})
    strategy.dc_layer = None  # checks target delivery, not DC: the batch carries no mask / measured_kspace
    x, y = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
    strategy.validation_step(x, y, batch_data=None)
    assert torch.equal(seen["target"], y)


def test_offer_forward_kwargs_accepts_a_plain_callable_generator():
    from types import SimpleNamespace

    class _Gen:
        def __call__(self, x):
            return x

    strategy = PhysicsDrivenTrainingStrategy.__new__(PhysicsDrivenTrainingStrategy)
    strategy.loop_state = LoopState()
    strategy.env = SimpleNamespace(generator=_Gen())
    strategy.device = torch.device("cpu")
    kwargs = {"target": torch.zeros(1)}
    strategy._offer_forward_kwargs(torch.zeros(1, 1, 4, 4), kwargs, None)
    assert "target" not in kwargs


def _bloch_built_with(**kwargs):
    from types import SimpleNamespace

    from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema
    from spectramr.infrastructure.training.strategies.physics_driven_strategy import (
        PhysicsDrivenTrainingStrategy,
    )

    s = object.__new__(PhysicsDrivenTrainingStrategy)
    s.device = torch.device("cpu")
    entry = LossComponentConfig(name="bloch_residual", weight=0.7, kwargs=kwargs)
    s.config = SimpleNamespace(
        losses=LossConfigSchema(policy={"output_domain": "kspace"}, kspace_losses=[entry])
    )
    return s._build_bloch_loss()


def test_bloch_entry_kwargs_reach_the_built_loss() -> None:
    from spectramr.infrastructure.training.strategies.physics_driven_strategy import (
        PhysicsDrivenTrainingStrategy,
    )

    assert "bloch_residual" in PhysicsDrivenTrainingStrategy.routed_loss_kwargs
    built = _bloch_built_with(dt=2e-3, gamma=1.0)
    assert (built.dt, built.gamma) == (2e-3, 1.0)
    assert _bloch_built_with().dt == 1e-3
    with pytest.raises(Exception, match="bogus"):
        _bloch_built_with(bogus=1)


def test_training_applies_the_conditioning_and_post_model_chain(strategy, mock_env):
    """Validation applies both, so a training step without them fits another network."""
    lr_image = torch.randn(2, 1, 64, 64)
    raw = mock_env.generator.return_value
    with (
        patch.object(strategy, "_apply_input_conditioning", side_effect=lambda x, ctx: x + 1),
        patch(
            "spectramr.infrastructure.training.strategies.reconstruction.apply_post_model",
            side_effect=lambda chains, out, ctx: 2 * out,
        ),
    ):
        out, _ = strategy._generate_predictions(lr_image, {}, {"use_dc": False})
    assert torch.equal(mock_env.generator.call_args[0][0], lr_image + 1)
    assert torch.equal(out, 2 * raw)
