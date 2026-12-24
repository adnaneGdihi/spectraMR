from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from spectramr.config.schemas.loss import LossConfigSchema, ReconstructionLossesConfig
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy
from spectramr.infrastructure.training.strategies.vae import VAETrainingStrategy

from tests.utils.config_block_stub import block_stub
from tests.utils.data_config_stub import DataConfigStub


# --- Helper Classes for Config ---
def MockLossesConfig():  # noqa: N802 -- factory, so the call site is unchanged
    """The real `losses:` schema with one enabled image loss.

    The hand-written double restated every `enable_*`/`lambda_*` leaf and still
    lacked what the loss builder reads off the block itself.
    """
    return LossConfigSchema(
        policy={"output_domain": "image"},
        reconstruction=ReconstructionLossesConfig(
            enable_l1=True, lambda_l1=1.0, warmup_iterations=0
        ),
    )


class MockKspaceConfig:
    def __init__(self):
        self.enable_kspace_recon = False
        self.enforce_hermitian_symmetry = False


class MockPhysicsTopConfig:
    def __init__(self):
        self.kspace = MockKspaceConfig()
        self.data_consistency = MagicMock()
        self.data_consistency.enabled = False
        # Real PhysicsConfigSchema (src/config/schemas/physics.py:1005) populates
        # these via default_factory, so they're always present at runtime.
        # _log_config_features in base.py reads them — keep the mock surface
        # in sync or AttributeError fires before the `enabled` short-circuit.
        self.compressed_sensing = MagicMock()
        self.compressed_sensing.enabled = False
        self.pinn = MagicMock()
        self.pinn.enabled = False
        self.digital_twin = MagicMock()
        self.digital_twin.enabled = False


def MockOptimizationConfig():  # noqa: N802 -- kept as a factory so call sites are unchanged
    """The real `optimization:` schema with the legacy flat knobs routed home.

    Was a hand-rolled class carrying `gradient_clip_value` / `clip_method` /
    `enable_gradient_clipping` flat. Production reads
    `optimization.gradient.clip.{value,method,enabled}`, so the reader saw none
    of them and fell back to schema defaults -- the test then pinned values it
    never chose. All five kwargs below were checked against
    `flat_to_canonical("optimization")`; an unrouted one becomes a stray
    attribute and silently reintroduces exactly that failure.
    """
    return block_stub(
        "optimization",
        gradient_clip_value=1.0,
        enable_gradient_clipping=True,
        gradient_clip_method="norm",
        use_amp=False,
        gradient_accumulation_steps=1,
    )


def MockLoggingConfig():  # noqa: N802 -- factory, so call sites are unchanged
    """The real `logging:` schema; the flat double was missing `intervals`.

    `strategies/base.py` reads `logging.intervals.*`, which a two-attribute
    stand-in cannot provide. Kept as a factory so the two call sites read the
    same as before.
    """
    return block_stub("logging", log_gradients=False, log_interval=100)


class MockMetricsConfig:
    def __init__(self):
        self.compute_psnr = True
        self.domain = "image"
        self.transform = None


class MockModelConfig:
    """The `model:` block readers walk; the flat double was missing the critic.

    Same defect as `MockDataConfig` below: `discriminator_component` is a
    declared field on `ModelConfigSchema`, so Pydantic materializes it on every
    real config -- `None` when the arm configures no critic. Omitting it here
    made this double assert a shape the schema does not have, and the elected
    critic-name owner raises on that by design rather than reporting "this arm
    has no critic" (#1921, non-negotiable 3).
    """

    def __init__(self):
        self.domain = "image"
        self.target_domain = "image"
        self.in_channels = 1
        self.out_channels = 1
        self.model_type = "gan"
        self.discriminator_component = None


def MockDataConfig():  # noqa: N802 -- factory, so call sites are unchanged
    """The real `data:` schema; the flat double was missing `processing`.

    Readers walk `data.processing.*` after the decomposition, which a
    three-attribute stand-in cannot provide. `prior_loading` is left as a
    MagicMock override because the test only needs its `.enabled` gate.
    """
    stub = DataConfigStub(normalize_kspace=False, normalization_kwargs={})
    stub.prior_loading = MagicMock()
    stub.prior_loading.enabled = False
    return stub


class MockDiffusionConfig:
    def __init__(self):
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        self.timesteps = 1000
        self.num_timesteps = 1000
        self.noise_schedule = "linear"
        # `DiffusionTrainingStrategy.__init__` forwards `beta_start`/`beta_end`
        # UNCONDITIONALLY (issue #799). A hand-rolled double that omits them is a
        # second implementation of the schema missing fields the reader requires.
        # Sourced from the schema rather than restated: a third copy of these
        # numbers is how the defaults drift apart in the first place.
        fields = DiffusionTrainingConfigSchema.model_fields
        self.beta_start = fields["beta_start"].default
        self.beta_end = fields["beta_end"].default
        self.prediction_type = fields["prediction_type"].default


class MockTrainingConfig:
    def __init__(self):
        self.losses = MockLossesConfig()
        self.optimization = MockOptimizationConfig()
        self.logging = MockLoggingConfig()
        self.metrics = MockMetricsConfig()
        self.model = MockModelConfig()
        self.physics = MockPhysicsTopConfig()
        self.data = MockDataConfig()
        self.validation = None
        self.training = MagicMock()
        self.training.diffusion = MockDiffusionConfig()
        self.training.enforce_output_range = False
        self.deep_supervision_weight = 0.0
        self.acceleration = {}


# --- Fixtures ---


@pytest.fixture
def mock_loss_computer():
    with patch("spectramr.models.losses.computers.UnifiedGANLossComputer") as mock:
        yield mock


@pytest.fixture
def mock_diffusion_loss_computer():
    with patch("spectramr.models.losses.computers.UnifiedDiffusionLossComputer") as mock:
        yield mock


@pytest.fixture
def mock_vae_loss_computer():
    with patch("spectramr.models.losses.computers.UnifiedVAELossComputer") as mock:
        yield mock


@pytest.fixture
def mock_env():
    # We use a simple MagicMock and assign concrete config
    env = MagicMock()
    env.config = MockTrainingConfig()
    env.losses = {}  # the director's stack
    env.device = torch.device("cpu")

    # Mock generator/discriminator
    env.generator = MagicMock(spec=nn.Module)
    env.generator.parameters.return_value = iter([])
    env.generator.training = True

    env.discriminator = MagicMock(spec=nn.Module)
    env.discriminator.parameters.return_value = iter([])
    env.discriminator.training = True

    env.opt_g = MagicMock()
    env.opt_d = MagicMock()

    return env


@pytest.fixture
def mock_state(mock_env):
    state = MagicMock(spec=TrainingEnvironment)
    state.config = mock_env.config
    state.device = mock_env.device
    state.generator = mock_env.generator
    state.discriminator = mock_env.discriminator
    state.opt_g = mock_env.opt_g
    state.opt_d = mock_env.opt_d
    state.step = 0
    state.epoch = 0

    # Critical: Ensure attributes are accessible
    state.model_type = "gan"
    return state


@patch("spectramr.infrastructure.di.di_container.resolve_service")
def test_gan_strategy_init(mock_resolve, mock_env, mock_state, mock_loss_computer):
    mock_resolve.return_value = MagicMock()  # LoggingService

    # GANTrainingStrategy init
    strategy = GANTrainingStrategy(env=mock_env, device="cpu", state=mock_state)

    assert strategy is not None
    assert hasattr(strategy, "loss_computer")
    # Check mixin methods
    assert hasattr(strategy, "setup_adversarial")
    # Check inheritance
    assert isinstance(strategy, BaseTrainingStrategy)


@patch("spectramr.infrastructure.di.di_container.resolve_service")
def test_diffusion_strategy_init(
    mock_resolve, mock_env, mock_state, mock_diffusion_loss_computer
):
    mock_resolve.return_value = MagicMock()

    # Update config for diffusion
    mock_state.config.model.model_type = "diffusion"

    strategy = DiffusionTrainingStrategy(env=mock_env, device="cpu", state=mock_state)

    assert strategy is not None
    assert hasattr(strategy, "loss_computer")
    # Check KspaceMixin methods
    assert hasattr(strategy, "setup_kspace_components")
    # Check inheritance
    assert isinstance(strategy, BaseTrainingStrategy)


@patch("spectramr.infrastructure.di.di_container.resolve_service")
def test_vae_strategy_init(mock_resolve, mock_env, mock_state, mock_vae_loss_computer):
    mock_resolve.return_value = MagicMock()

    mock_state.config.model.model_type = "vae"

    # VAETrainingStrategy(env, device, state, **kwargs)
    strategy = VAETrainingStrategy(env=mock_env, device="cpu", state=mock_state)

    assert strategy is not None
    assert hasattr(strategy, "loss_computer")
    # Check PerceptualMixin methods via Base
    assert hasattr(strategy, "_compute_training_metrics")
    assert hasattr(strategy, "validation_step")
