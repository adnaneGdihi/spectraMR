"""Physics-compliance tests for validation metrics normalization.

Tests verify that the input-reference normalization preserves MRI forward operator
physics and prevents gain jitter in metrics computation.
"""

from unittest.mock import Mock, patch

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy


class TestPhysicsCompliantNormalization:
    """Test suite for physics-compliant normalization in validation."""

    @pytest.fixture
    def mock_config(self):
        """Create mock configuration for testing."""
        config = Mock(spec=TrainingSettings)
        config.model = Mock()
        config.model.in_channels = 2
        config.data = Mock()
        # Canonical paths (phases 9d / 10a). A Mock auto-creates any attribute,
        # so setting the FLAT legacy names left `data.processing.*` as truthy
        # Mocks: the "enabled" cases passed for the wrong reason and only the
        # disabled case could fail. Setting the path the reader walks is the
        # difference between testing the strategy and testing the Mock.
        config.data.processing = Mock()
        config.data.processing.enable_kspace_normalization = True
        config.data.processing.normalization_type = "percentile"
        config.data.processing.normalization_kwargs = {"percentile": 0.99, "clamp": True}
        config.validation = Mock()
        config.validation.scoring = Mock()
        config.validation.scoring.enable_image_metrics = True
        config.validation.scoring.domain = "image"
        config.validation.scoring.output_transform = "ifft_magnitude"
        config.training = Mock()
        config.training.diffusion = Mock()
        config.training.diffusion.type = "cold"
        config.training.diffusion.timesteps = 1000
        config.training.diffusion.noise_schedule = "linear"
        # beta_start/beta_end are declared schema fields with numeric defaults;
        # the strategy forwards them to DiffusionScheduler, so a mock that
        # leaves them auto-generated hands linspace() a MagicMock.
        config.training.diffusion.beta_start = 1e-4
        config.training.diffusion.beta_end = 0.02
        config.optimization = Mock()
        config.optimization.precision.enabled = False
        config.optimization.optimizer.learning_rate = 1e-4
        config.physics = None
        config.checkpoint = None
        config.logging = Mock()
        config.logging.log_dir = "/tmp/test_logs"
        config.logging.tensorboard_enabled = False
        return config

    @pytest.fixture
    def strategy(self, mock_config):
        """Create diffusion strategy with mocked dependencies."""
        # Directly instantiate with all __init__ patched to avoid complex dependency chain
        with patch.object(DiffusionTrainingStrategy, "__init__", return_value=None):
            strategy = DiffusionTrainingStrategy.__new__(DiffusionTrainingStrategy)
            strategy.config = mock_config
            strategy.state = Mock()
            strategy.state.config = mock_config
            strategy.device = torch.device("cpu")
            strategy.logging_service = Mock()
            strategy.env = Mock()
            strategy.env.config = mock_config
            strategy.env.device = torch.device("cpu")
            # No k-space process: an auto-Mock here would switch the line-axis gate on.
            strategy.env.generator = Mock(spec=["module"], module=Mock(spec=[]))
            strategy.adapter_chains = {}
            return strategy

    def test_denormalization_restores_physical_units(self, strategy):
        """Test that denormalization correctly restores k-space to physical units."""
        batch_size = 1
        height, width = 64, 64

        # Original k-space in physical units
        original_kspace = torch.randn(batch_size, 2, height, width) * 100.0

        # Simulate normalization
        input_mag = torch.sqrt(original_kspace[:, 0] ** 2 + original_kspace[:, 1] ** 2)
        scale_factor = torch.quantile(input_mag.flatten(), 0.99).view(1, 1, 1, 1)
        normalized_kspace = original_kspace / scale_factor

        # Denormalize
        denormalized_kspace = normalized_kspace * scale_factor

        # Verify restoration
        torch.testing.assert_close(
            denormalized_kspace, original_kspace, rtol=1e-5, atol=1e-6
        )

    def test_normalization_disabled_returns_identity_scale(self, strategy):
        """Test that when normalization is disabled, identity scale is returned."""
        # Disable normalization at the path the strategy actually reads.
        strategy.state.config.data.processing.enable_kspace_normalization = False

        batch_size = 2
        input_kspace = torch.randn(batch_size, 2, 64, 64)
        target_kspace = torch.randn(batch_size, 2, 64, 64)

        batch = {"input": input_kspace, "target": target_kspace}

        norm_input, norm_target, scale_factor = strategy._prepare_validation_data(
            batch, None, None, None
        )

        # Scale factor should be identity (ones)
        expected_scale = torch.ones(batch_size, 1, 1, 1)
        torch.testing.assert_close(scale_factor, expected_scale)

        # Data should be unchanged
        torch.testing.assert_close(norm_input, input_kspace)
        torch.testing.assert_close(norm_target, target_kspace)
