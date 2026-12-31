"""Unit tests for DataBuilder."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from spectramr.config.schemas.physics import PhysicsConfigSchema
from spectramr.config.schemas.seeds import RunSeedsSchema
from spectramr.config.settings import TrainingSettings
from spectramr.data.builders.loader_plan import pin_memory_decision
from spectramr.data.splits.split_provenance import SplitProvenance
from spectramr.infrastructure.builders.context import BuilderContext
from spectramr.infrastructure.training.builders.data_builder import DataBuilder
from tests.utils.data_config_stub import DataConfigStub


@pytest.fixture
def mock_settings():
    """Create mock settings with data config."""
    settings = MagicMock(spec=TrainingSettings)
    # A bare MagicMock answers EVERY attribute, so `data.sampling.patch_size`
    # returned a Mock rather than raising -- the reader then carried a Mock into
    # a shape check instead of a list. DataConfigStub builds the sub-blocks from
    # the real schema and routes each legacy kwarg to its canonical home
    # (patch_size -> sampling.patch_size, batch_size -> loader.batch_size,
    # num_workers -> loader.num_workers, kspace_percentile ->
    # processing.kspace_percentile).
    settings.data = DataConfigStub(
        dataset_type="universal",
        batch_size=4,
        num_workers=0,
        patch_size=[64, 64],
        kspace_percentile=0.99,
    )
    # Phase 11: the reader walks `settings.undersampling`, not `.acceleration`.
    settings.undersampling = MagicMock()
    settings.undersampling.base_acceleration = 1.0
    settings.undersampling.max_acceleration = 1.0
    settings.undersampling.center_fraction = 1.0
    # Real defaults: a Mock `physics` would answer `apply_as_transform` truthy.
    settings.physics = PhysicsConfigSchema()
    return settings


def _declare_seeds(builder) -> None:
    """The ablation shuffle derives from run.seed; a mock config declares none."""
    builder._config.run = SimpleNamespace(seed=0, seeds=RunSeedsSchema())
    builder._config.training = None


@pytest.fixture
def builder(mock_settings):
    """Create DataBuilder instance."""
    return DataBuilder(mock_settings)


class TestDataBuilder:
    """Test DataBuilder functionality."""

    def test_initialization(self, builder):
        """Test builder initialization."""
        assert builder._loaders == {}

    def test_init_accepts_legacy_config_arg(self, mock_settings):
        """Legacy ``DataBuilder(config)`` call site keeps working (Phase-0 shim).

        The ``@accepts_builder_context`` adapter normalizes the legacy
        positional ``(config)`` shape into a ``BuilderContext`` before the
        migrated ``__init__(self, ctx)`` body runs.
        """
        legacy = DataBuilder(mock_settings)
        assert legacy._config is mock_settings
        assert legacy._loaders == {}

    def test_init_accepts_builder_context(self, mock_settings):
        """Canonical ``DataBuilder(BuilderContext(config=...))`` construction."""
        ctx = BuilderContext(config=mock_settings)
        canonical = DataBuilder(ctx)
        assert canonical._config is mock_settings
        assert canonical._loaders == {}

    def test_legacy_and_context_construction_equivalent(self, mock_settings):
        """Both construction shapes produce equivalent builder state."""
        legacy = DataBuilder(mock_settings)
        canonical = DataBuilder(BuilderContext(config=mock_settings))

        assert legacy._config is canonical._config
        assert legacy._loaders == canonical._loaders == {}

    @patch(
        "spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector"
    )
    def test_build_train_val_loaders_success(self, mock_director_cls, builder):
        """Test successful creation of train/val loaders.

        DataBuilder routes through ``DataPipelineDirector.build_dataloaders``
        (Phase-7 SSOT). The previous ``ConsolidatedDatasetFactory`` path is
        deprecated and emits a ``DeprecationWarning``; the patch target
        must follow the active import.
        """
        mock_train = MagicMock()
        mock_val = MagicMock()
        mock_director = MagicMock()
        mock_director.build_dataloaders.return_value = (mock_train, mock_val)
        mock_director_cls.return_value = mock_director

        builder.build_train_val_loaders()

        assert builder._loaders["train"] == mock_train
        assert builder._loaders["val"] == mock_val
        assert "test" not in builder._loaders

    @patch(
        "spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector"
    )
    def test_the_director_partition_stamp_is_kept_for_provenance(self, mock_director_cls, builder):
        stamp = SplitProvenance(dataset_route={"name": "nifti_paired"})
        mock_director = MagicMock()
        mock_director.build_dataloaders.return_value = (MagicMock(), MagicMock())
        mock_director.split_provenance = stamp
        mock_director.group_vocabulary = vocab = object()
        mock_director_cls.return_value = mock_director

        builder.build_train_val_loaders()

        # The record is frozen, so the builder holds the director's own; nothing can edit it.
        assert builder.split_provenance is stamp
        assert builder.group_vocabulary is vocab

    @patch(
        "spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector"
    )
    def test_explicit_pin_memory_false_is_honored_on_cuda(
        self, mock_director_cls, builder
    ):
        """Pitfall-#15 regression (2026-07-02): an explicit ``data.pin_memory:
        false`` must reach the director as ``pin_memory=False`` even on a CUDA
        box — the old code forced ``torch.cuda.is_available()`` unconditionally,
        making the knob a silent no-op."""
        # Rebind the block rather than mutating it: the loader sub-block is
        # frozen like a live config, so an in-place set raises. It only
        # appeared to work while `data` was a MagicMock -- i.e. the test
        # could never have run against the real schema.
        builder._config.data.loader = builder._config.data.loader.model_copy(
            update={"pin_memory": False}
        )
        mock_director = MagicMock()
        mock_director.build_dataloaders.return_value = (MagicMock(), MagicMock())
        mock_director_cls.return_value = mock_director

        builder.build_train_val_loaders()

        _, kwargs = mock_director.build_dataloaders.call_args
        # DataBuilder no longer gates pin: the director owns it, and it reads the config.
        assert kwargs.get("pin_memory") is None
        assert (
            pin_memory_decision(kwargs.get("pin_memory"), builder._config.data, cuda_available=True)
            is False
        )

    @patch(
        "spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector"
    )
    def test_pin_memory_true_still_gated_on_cuda(
        self, mock_director_cls, builder
    ):
        """``pin_memory: true`` (default) stays gated on real CUDA — no pinned
        host memory / warning on CPU-only runs."""
        # Rebind the block rather than mutating it: the loader sub-block is
        # frozen like a live config, so an in-place set raises. It only
        # appeared to work while `data` was a MagicMock -- i.e. the test
        # could never have run against the real schema.
        builder._config.data.loader = builder._config.data.loader.model_copy(
            update={"pin_memory": True}
        )
        mock_director = MagicMock()
        mock_director.build_dataloaders.return_value = (MagicMock(), MagicMock())
        mock_director_cls.return_value = mock_director

        builder.build_train_val_loaders()

        _, kwargs = mock_director.build_dataloaders.call_args
        assert kwargs.get("pin_memory") is None
        assert (
            pin_memory_decision(kwargs.get("pin_memory"), builder._config.data, cuda_available=False)
            is False
        )

    def test_build_train_val_loaders_missing_config(self, builder):
        """Test error when data config is missing."""
        builder._config.data = None
        with pytest.raises(ValueError, match="TrainingSettings.data is required"):
            builder.build_train_val_loaders()

    def test_ablation_subsets_are_refused_by_name_without_building_a_loader(self, builder):
        from spectramr.data.plane_spec.errors import PlaneRefused

        with patch.object(builder, "build_train_val_loaders") as build, pytest.raises(
            PlaneRefused
        ) as err:
            builder.build_ablation_subsets([0.5], seed=0)
        assert (err.value.area, err.value.kind) == ("loader", "ablation_subsets")
        build.assert_not_called()
        assert not [k for k in builder._loaders if k.startswith("ablation_")]


class TestLoaderConstructionRoutesThroughTheLeafBuilder:
    """``DataBuilder`` constructs no ``DataLoader`` itself; the director's plane entry does.

    ``scripts/ci/check_dataloader_construction_ssot.py`` is the standing gate.
    """

    def test_no_direct_dataloader_construction_remains(self) -> None:
        """The module-level fact, asserted with the same AST resolution the CI
        gate uses rather than a substring search — ``torch.utils.data.DataLoader``
        and a bare ``DataLoader`` are different spellings of the same defect."""
        import ast
        import inspect

        from spectramr.infrastructure.training.builders import data_builder

        tree = ast.parse(inspect.getsource(data_builder))
        constructions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (
                (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "DataLoader"
                )
                or (isinstance(node.func, ast.Name) and node.func.id == "DataLoader")
            )
        ]
        assert constructions == [], (
            "DataBuilder constructs a DataLoader directly again; route it "
            "through DataPipelineDirector (data.md SSOT)."
        )


class TestMultiDomainRouting:
    """``data.multi_domain.enabled`` must actually route to the balancer.

    Before this wire, ``build_multi_domain_dataloaders`` had zero callers: an
    arm declaring ``multi_domain.enabled: true`` got an ordinary single-corpus
    loader and the run reported success, so domain adaptation was advertised
    and inert (pitfall #16). The schema field's own description names the
    method as the contract.
    """

    def test_builder_consults_multi_domain(self) -> None:
        """The seam: DataBuilder must branch on the flag."""
        import inspect

        from spectramr.infrastructure.training.builders.data_builder import DataBuilder
        src = inspect.getsource(DataBuilder.build_train_val_loaders)
        code = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith("#")
        )
        assert "multi_domain" in code, (
            "DataBuilder ignores data.multi_domain, so the knob is inert"
        )
        assert "build_multi_domain_dataloaders(" in code

    def test_enabled_flag_selects_the_balancer(self, monkeypatch) -> None:
        """enabled=true calls the balancer builder; enabled=false does not."""
        from spectramr.infrastructure.builders.directors import (
            data_pipeline_director as dpd,
        )

        calls: list[str] = []

        def _fake_multi(self, **kwargs):
            calls.append("multi")
            return object()

        def _fake_single(self, **kwargs):
            calls.append("single")
            return (object(), object())

        monkeypatch.setattr(
            dpd.DataPipelineDirector, "build_multi_domain_dataloaders", _fake_multi
        )
        monkeypatch.setattr(
            dpd.DataPipelineDirector, "build_dataloaders", _fake_single
        )

        from spectramr.config.schemas.data import (
            DataConfigSchema,
            DomainConfigSchema,
            MultiDomainConfigSchema,
        )
        from spectramr.infrastructure.builders.context import BuilderContext
        from spectramr.infrastructure.training.builders.data_builder import DataBuilder

        def _run(enabled: bool) -> list[str]:
            calls.clear()
            md = MultiDomainConfigSchema(
                enabled=enabled,
                domains=[
                    DomainConfigSchema(name="a", data_root="/data/A"),
                    DomainConfigSchema(name="b", data_root="/data/B"),
                ]
                if enabled
                else [],
            )

            class _Settings:
                def __init__(self):
                    self.data = DataConfigSchema(multi_domain=md)
                    self.validation = None

            DataBuilder(BuilderContext(config=_Settings())).build_train_val_loaders()
            return list(calls)

        assert "multi" in _run(True)
        off = _run(False)
        assert "multi" not in off and "single" in off


def test_the_test_loader_batch_size_is_owned_by_the_test_split(monkeypatch):
    """The data builder passes no batch size: the validation one would make rows batch means."""
    from types import SimpleNamespace

    from spectramr.infrastructure.builders.directors import test_split
    from spectramr.infrastructure.training.builders.data_builder import DataBuilder

    seen = {}
    monkeypatch.setattr(test_split, "declares_test_set", lambda cfg: True)
    monkeypatch.setattr(test_split, "build_test_loader", lambda cfg, dev, **kw: seen.update(kw) or "t")
    builder = DataBuilder.__new__(DataBuilder)
    builder._config = SimpleNamespace(data=SimpleNamespace(loader=SimpleNamespace(num_workers=2)))
    builder._loaders, builder._device = {}, None
    builder.build_test_loader()
    assert builder._loaders["test"] == "t" and "val_batch_size" not in seen


@patch("spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector")
def test_num_workers_is_read_without_a_silent_default(mock_director_cls, builder):
    """``num_workers`` always exists on the loader schema; a missing field must raise,
    not quietly build the loaders with a hardcoded 4 workers."""
    builder._config.data.loader = SimpleNamespace(batch_size=2)
    # build_train_val_loaders wraps the failure in ValueError; the cause is the missing field.
    with pytest.raises(ValueError, match="num_workers"):
        builder.build_train_val_loaders()
    mock_director_cls.return_value.build_dataloaders.assert_not_called()


@patch("spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector")
def test_validation_disabled_attaches_no_val_loader(mock_director_cls, builder):
    """``validation.enabled: false`` was read by nothing (issue #673): the loader was
    attached and the loop validated anyway. The builder is the flag's one owner now."""
    mock_director = MagicMock()
    mock_director.build_dataloaders.return_value = (MagicMock(name="train"), MagicMock(name="val"))
    mock_director_cls.return_value = mock_director
    builder._config.validation = SimpleNamespace(
        enabled=False, loader=SimpleNamespace(batch_size=None, shuffle=False)
    )

    builder.build_train_val_loaders()

    assert "train" in builder._loaders
    assert "val" not in builder._loaders


@patch("spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector")
def test_the_real_validation_loader_of_a_mixed_run_is_attached(mock_director_cls, builder):
    director = MagicMock()
    director.build_mixed_dataloaders.return_value = (MagicMock(name="train"), MagicMock(name="val"))
    director.real_val_loader = "real val"
    mock_director_cls.return_value = director
    builder._config.data.mixed = SimpleNamespace()
    builder.build_train_val_loaders()
    assert builder._loaders["val_real"] == "real val"


@patch("spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector")
def test_validation_enabled_true_still_attaches_the_val_loader(mock_director_cls, builder):
    mock_director = MagicMock()
    mock_val = MagicMock(name="val")
    mock_director.build_dataloaders.return_value = (MagicMock(name="train"), mock_val)
    mock_director_cls.return_value = mock_director
    builder._config.validation = SimpleNamespace(
        enabled=True, loader=SimpleNamespace(batch_size=None, shuffle=False)
    )

    builder.build_train_val_loaders()

    assert builder._loaders["val"] is mock_val


def test_no_inference_loader_owner() -> None:
    """Inference loaders route through DataPipelineDirector, not a DataBuilder method."""
    assert not hasattr(DataBuilder, "build_inference_loader")



@patch("spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector")
def test_the_train_val_build_passes_the_training_role(mock_director_cls, builder) -> None:
    mock_director_cls.return_value.build_dataloaders.return_value = (MagicMock(), MagicMock())
    builder.build_train_val_loaders()
    kwargs = mock_director_cls.return_value.build_dataloaders.call_args.kwargs
    # Always strict (user decision): a train/val build refuses any subject overlap (I10).
    assert kwargs["split_role"].value == "training"


@pytest.mark.parametrize("test_only", [True, False])
@patch("spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector")
def test_only_a_test_only_run_reads_its_train_and_val_files_in_place(mock_director_cls, test_only) -> None:
    """The barely read loaders are not copied to the node; the test loader still is."""
    from tests.unit.config.test_settings import _minimal_config

    raw = _minimal_config()
    raw["data"]["staging"] = {"mode": "node_local", "root": "/scratch"}
    raw["data"]["source"] = {**raw["data"].get("source", {}), "test_index_path": "test.json"}
    raw["training"] = {**raw.get("training", {}), "test_pass_only": test_only}
    mock_director_cls.return_value.build_dataloaders.return_value = (MagicMock(), MagicMock())
    config = TrainingSettings.settings_from_dict(raw)
    DataBuilder(config).build_train_val_loaders().build_test_loader()
    configs = [getattr(c.args[0], "config", c.args[0]) for c in mock_director_cls.call_args_list]
    modes = [config.data.staging.mode for config in configs]
    assert modes == ["off" if test_only else "node_local", "node_local"]


@pytest.mark.parametrize(
    ("model_type", "fraction", "val_only"),
    [("classical_recon", 1.0, True), ("classical_recon", 0.1, False), ("unet", 0.1, False)],
)
@patch("spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector")
def test_a_whole_pool_builds_no_train_loader(
    mock_director_cls, model_type, fraction, val_only
) -> None:
    """Which models may declare 1 is the director's check (``test_build_preflight.py``)."""
    from tests.unit.config.test_settings import _minimal_config

    raw = _minimal_config()
    raw["model"] = {**raw["model"], "model_type": model_type}
    raw["data"]["split"] = {"type": "random", "validation_fraction": fraction}
    config = TrainingSettings.settings_from_dict(raw)
    mock_director_cls.return_value.build_dataloaders.return_value = (None, MagicMock())
    DataBuilder(config).build_train_val_loaders()
    assert mock_director_cls.return_value.build_dataloaders.call_args.kwargs["val_only"] is val_only


def test_a_mixed_arm_is_built_by_the_mixed_build_and_no_other_arm_is(monkeypatch) -> None:
    from spectramr.config.schemas.data import DataConfigSchema
    from spectramr.infrastructure.builders.directors import data_pipeline_director as dpd

    calls: list[tuple[str, dict]] = []

    def _records(name):
        return lambda self, **kwargs: calls.append((name, kwargs)) or (object(), object())

    monkeypatch.setattr(dpd.DataPipelineDirector, "build_mixed_dataloaders", _records("mixed"))
    monkeypatch.setattr(dpd.DataPipelineDirector, "build_dataloaders", _records("single"))
    side = {"loader": {"batch_size": 1, "num_workers": 3}, "domain": {"target_channels": 8}}
    twin = {**side, "dataset_type": "scanner_twin"}
    twin["domain"] = {"output": "kspace", "target_channels": 8}
    mixed = {"real_share": 0.5, "real": {**side, "dataset_type": "m4raw"}}
    for block in ({**twin, "mixed": mixed}, twin):
        config = SimpleNamespace(data=DataConfigSchema.model_validate(block), validation=None)
        ctx = BuilderContext(config=config, device=torch.device("cpu"))
        DataBuilder(ctx).build_train_val_loaders()
    assert [name for name, _ in calls] == ["mixed", "single"]
    assert calls[0][1]["num_workers"] == 3
