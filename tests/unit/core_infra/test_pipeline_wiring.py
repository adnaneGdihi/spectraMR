"""Unit tests for the top-level pipeline orchestration."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.core.seeding import STREAM_SPECS, SeedStream
from spectramr.data import precision as data_precision
from spectramr.infrastructure.training import precision_reconciliation
from spectramr.pipelines.training import run_training_pipeline


class TestPipelineWiring:
    """Verify orchestration from config down to strategy execution."""

    @pytest.fixture(autouse=True)
    def _restore_precision_state(self, monkeypatch):
        # The pipeline declares the compute dtype process-wide; leave it as found.
        monkeypatch.setattr(data_precision, "_declared_compute", data_precision._declared_compute)
        monkeypatch.setattr(precision_reconciliation, "_active", precision_reconciliation._active)

    @pytest.fixture
    def mock_config(self):
        config = MagicMock(spec=TrainingSettings)
        # ``run`` is a pydantic field, not a class attribute, so ``spec=`` does not provide it.
        config.run = MagicMock()
        config.run.seed = 42
        # The seed plan reads run.seeds and training.deterministic as a real run has them.
        seed_keys = {
            STREAM_SPECS[s].seeds_key or s.value: None for s in SeedStream if STREAM_SPECS[s].user_facing
        }
        config.run.seeds = SimpleNamespace(split=0, strict=False, **seed_keys)
        config.training = MagicMock()
        config.training.deterministic = "warn"
        # A bare MagicMock attribute is truthy, which would select the evaluation-only path.
        config.training.validate_only = False
        config.training.enable_cudnn = True  # a bool, read by apply_enable_cudnn
        config.training.output_dir = "/tmp/fake_output"
        config.logging = MagicMock()
        config.logging.run_name = "test_run"
        config.logging.tracking_service = "none"
        config.logging.enable_experiment_tracking = False
        config.metadata = {"name": "test_run"}
        config.model = MagicMock()
        config.model.model_type = "dummy_model"
        config.model.target_domain = "image"
        config.data = MagicMock()
        config.data.loader.batch_size = 32
        config.data.precision = SimpleNamespace(mode="single")  # reconciled against training precision
        config.data.domain = SimpleNamespace(output="image")
        config.optimization = MagicMock()
        config.optimization.precision = SimpleNamespace(
            enabled=False, dtype="float32", allow_tf32=False, float32_matmul_precision="highest"
        )
        config.optimization.gradient.clip.value = 1.0
        config.optimization.gradient.detect_anomalies = False
        config.metrics = None
        config.losses = MagicMock()
        config.losses.get_enabled_losses.return_value = {"l1": 1.0}
        return config

    @patch("spectramr.pipelines.training.pipeline.seeding.seed_libraries")
    @patch("spectramr.pipelines.training.pipeline.seeding.validate_config_health")
    @patch("spectramr.pipelines.training.pipeline.bootstrap_phase.bootstrap")
    @patch("spectramr.pipelines.training.pipeline.environment.TrainingEnvironmentDirector")
    @patch("spectramr.pipelines.training.pipeline.strategy_phase.TrainingStrategyFactory")
    @patch("spectramr.pipelines.training.loop.runner._execute_training_loop")
    def test_run_training_pipeline_wiring(
        self,
        mock_execute_loop,
        mock_strategy_factory_cls,
        mock_director_cls,
        mock_bootstrap,
        mock_validate,
        mock_set_seed,
        mock_config,
    ):
        """Test that the pipeline successfully instantiates the DI container, strategy, and loop."""

        # Setup mocks. validate_config_health now returns a HealthCheckReport,
        # not a bool — pipeline filters report.errors by check_name to fail
        # fast on domain mismatches.
        mock_report = MagicMock()
        mock_report.passed = True
        mock_report.errors = []
        mock_validate.return_value = mock_report

        mock_container = MagicMock()
        mock_logging = MagicMock()
        # No TensorBoard writer: the pipeline dumps the config into one, and a mock config has no dump.
        mock_logging.open_tensorboard.return_value = None
        mock_checkpoint = MagicMock()
        mock_metrics = MagicMock()

        def resolve_side_effect(interface):
            name = interface.__name__
            if "Logging" in name:
                return mock_logging
            if "Checkpoint" in name:
                return mock_checkpoint
            if "Metrics" in name:
                return mock_metrics
            return MagicMock()

        mock_container.resolve.side_effect = resolve_side_effect
        mock_bootstrap.build_container.return_value = mock_container

        mock_director = MagicMock()
        mock_pipeline = MagicMock()
        mock_pipeline.device = "cpu"
        mock_pipeline.models = {"generator": MagicMock(), "discriminator": MagicMock()}
        mock_pipeline.optimizers = {"main": MagicMock()}
        mock_pipeline.losses = {"primary": MagicMock()}
        mock_pipeline.data_loaders = {"train": [1, 2, 3]}

        mock_director.build_environment.return_value = mock_pipeline
        mock_director_cls.return_value = mock_director

        mock_strategy_factory = MagicMock()
        mock_strategy = MagicMock()
        mock_strategy_factory.create_strategy.return_value = mock_strategy
        mock_strategy_factory_cls.return_value = mock_strategy_factory

        mock_execute_loop.return_value = {"success": True}

        # Run pipeline
        result = run_training_pipeline(mock_config, device="cpu", is_sanity_check=True)

        # Asserts — the loop's success propagates. (run_training_pipeline augments
        # the loop result with wall-clock duration/throughput, so assert the
        # success flag rather than exact-equality with the mock's bare return.)
        assert result["success"] is True

        # 1. Bootstrapping
        mock_bootstrap.build_container.assert_called_once()
        container_call = mock_bootstrap.build_container.call_args
        assert container_call.args == (mock_config,)
        assert container_call.kwargs["device"] == "cpu"
        # The container also receives the run directory the pipeline resolved.
        assert container_call.kwargs["run_dir"].name == "sanity_check"
        # Logging, checkpoint and metrics; the memory service was deleted (core.memory_budget).
        assert mock_container.resolve.call_count >= 3

        # 2. Environment Director
        mock_director_cls.assert_called_once_with(mock_config)
        mock_director.build_environment.assert_called_once()

        # 3. Strategy Factory
        mock_strategy_factory.create_strategy.assert_called_once_with(
            env=mock_pipeline,
            logging_service=mock_logging,
            metrics_service=mock_metrics,
            checkpoint_service=mock_checkpoint,
        )

        # 4. Training Loop execution
        mock_execute_loop.assert_called_once()

        call_args = mock_execute_loop.call_args.args
        call_kwargs = mock_execute_loop.call_args.kwargs

        assert call_args[0] == mock_strategy
        assert call_args[1] == mock_pipeline
        assert call_kwargs["metrics_service"] == mock_metrics
        assert call_kwargs["is_sanity_check"] is True
