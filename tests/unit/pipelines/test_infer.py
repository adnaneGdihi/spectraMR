"""
Unit tests for pipelines/infer.py - Inference pipeline.

Tests the inference pipeline for model predictions.
"""

import inspect
import re
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
import torch.nn as nn

from spectramr.domain.exceptions import (
    ConfigurationError,
)
from spectramr.infrastructure.inference.predict_rung import RungServer

#: ``data.multi_contrast`` as the schema defaults it: predict conditions nothing.
_MC_OFF = SimpleNamespace(enabled=False)


class MockModel(nn.Module):
    """Simple mock model for testing."""

    def __init__(self, in_channels=2, out_channels=2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class TestInferencePipeline:
    """Tests for the inference pipeline."""

    def test_model_inference_basic(self):
        """Test basic model inference."""
        model = MockModel(2, 2)
        x = torch.randn(1, 2, 64, 64)

        with torch.no_grad():
            output = model(x)

        assert output.shape == x.shape

    def test_inference_with_eval_mode(self):
        """Test that inference uses eval mode."""
        model = MockModel(2, 2)
        model.eval()

        assert not model.training

    def test_inference_no_grad(self):
        """Test inference without gradient computation."""
        model = MockModel(2, 2)
        x = torch.randn(1, 2, 64, 64, requires_grad=True)

        with torch.no_grad():
            output = model(x)

        # Output should not require grad in no_grad context
        assert not output.requires_grad

    def test_batch_inference(self):
        """Test inference with batched input."""
        model = MockModel(2, 2)
        model.eval()

        for batch_size in [1, 4, 8]:
            x = torch.randn(batch_size, 2, 64, 64)
            with torch.no_grad():
                output = model(x)
            assert output.shape[0] == batch_size

    def test_inference_deterministic(self):
        """Test that inference is deterministic."""
        model = MockModel(2, 2)
        model.eval()
        x = torch.randn(1, 2, 32, 32)

        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)

        assert torch.allclose(out1, out2)


class TestSlidingWindowInference:
    """Tests for sliding window inference pattern."""

    def test_sliding_window_basic(self):
        """Test basic sliding window concept."""
        # Simulate sliding window on a large image
        full_image = torch.randn(1, 2, 256, 256)
        patch_size = 64
        stride = 32

        patches = []
        for i in range(0, full_image.shape[2] - patch_size + 1, stride):
            for j in range(0, full_image.shape[3] - patch_size + 1, stride):
                patch = full_image[:, :, i : i + patch_size, j : j + patch_size]
                patches.append(patch)

        assert len(patches) > 0
        assert all(p.shape == (1, 2, patch_size, patch_size) for p in patches)

    def test_overlapping_patches(self):
        """Test that overlapping patches cover the entire image."""
        H, W = 128, 128
        patch_size = 64
        stride = 32

        coverage = torch.zeros(H, W)
        for i in range(0, H - patch_size + 1, stride):
            for j in range(0, W - patch_size + 1, stride):
                coverage[i : i + patch_size, j : j + patch_size] += 1

        # Interior should be covered multiple times
        assert coverage[patch_size // 2, patch_size // 2] > 1


class TestTestTimeAugmentation:
    """Tests for Test Time Augmentation (TTA) pattern."""

    def test_tta_flips(self):
        """Test TTA with horizontal and vertical flips."""
        model = MockModel(2, 2)
        model.eval()
        x = torch.randn(1, 2, 64, 64)

        # Original
        with torch.no_grad():
            pred_orig = model(x)

        # Horizontal flip
        x_hflip = torch.flip(x, dims=[-1])
        with torch.no_grad():
            pred_hflip = model(x_hflip)
        pred_hflip = torch.flip(pred_hflip, dims=[-1])

        # Vertical flip
        x_vflip = torch.flip(x, dims=[-2])
        with torch.no_grad():
            pred_vflip = model(x_vflip)
        pred_vflip = torch.flip(pred_vflip, dims=[-2])

        # Average predictions
        pred_avg = (pred_orig + pred_hflip + pred_vflip) / 3

        assert pred_avg.shape == x.shape


class TestResolveInferenceParadigm:
    """The paradigm is the family the arm's training strategy class declares."""

    @staticmethod
    def _cfg(strategy_class):
        from types import SimpleNamespace

        return SimpleNamespace(
            training=SimpleNamespace(strategy_class=strategy_class, diffusion=None),
            model=SimpleNamespace(model_type="unet"),
        )

    _ROOT = "spectramr.infrastructure.training.strategies."

    def test_multi_stage_resolves_from_the_class_not_its_name(self):
        from spectramr.pipelines import infer

        cfg = self._cfg(self._ROOT + "pipeline_strategy.MultiTrainingStrategy")
        assert infer._resolve_inference_paradigm(cfg) == "multi"

    def test_a_class_named_multi_that_is_not_multi_stage_is_refused(self):
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.pipelines import infer

        cfg = self._cfg(self._ROOT + "multi_acquisition_strategy.ConcreteMultiAcquisitionStrategy")
        with pytest.raises(ConfigurationError, match="infer cannot serve ConcreteMultiAcquisitionStrategy"):
            infer._resolve_inference_paradigm(cfg)

    def test_a_subclass_inherits_its_family(self):
        from spectramr.pipelines import infer

        cfg = self._cfg(self._ROOT + "gan.GANTrainingStrategy")
        assert infer._resolve_inference_paradigm(cfg) == "gan"
        cfg = self._cfg(self._ROOT + "physics_driven_strategy.PhysicsDrivenTrainingStrategy")
        assert infer._resolve_inference_paradigm(cfg) == "reconstruction"


class TestInferenceAcceleratedRunContract:
    """Inference is a heavy pipeline: no accelerator → raise, never a CPU run.

    ``run_inference_pipeline`` used to do a bare ``torch.device(device)``, which
    neither honoured ``"auto"`` (``torch.device("auto")`` is a TypeError) nor
    checked CUDA availability — it built a cuda device object on a GPU-less host
    and only failed later, deep inside a ``.to(device)``. It now routes through
    the SSOT contract in :mod:`spectramr.core.compute_device`.
    """

    def test_pipeline_resolves_device_through_the_ssot(self) -> None:
        from pathlib import Path

        src = (
            Path(__file__).resolve().parents[3] / "src" / "spectramr" / "pipelines" / "infer.py"
        ).read_text()
        assert "resolve_torch_device" in src
        assert "device_obj = torch.device(device)" not in src, (
            "infer.py still builds the device without the accelerated-run "
            "contract; 'auto' would crash and a GPU-less host would degrade."
        )

    def test_no_accelerator_raises_for_infer(self, monkeypatch) -> None:
        import torch

        from spectramr.core.compute_device import (
            AcceleratorRequiredError,
            resolve_torch_device,
        )

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.delenv("FORCE_CPU", raising=False)

        with pytest.raises(AcceleratorRequiredError):
            resolve_torch_device("cuda", pipeline="infer")

    def test_explicit_cpu_inference_is_permitted(self, monkeypatch) -> None:
        import torch

        from spectramr.core.compute_device import resolve_torch_device

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        decision = resolve_torch_device("cpu", pipeline="infer")
        assert decision.device == "cpu"
        assert decision.cpu_opt_in is True


def test_infer_preprocess_gates_on_declared_normalization_fields() -> None:
    """The preprocessing gate read `config.data.normalize` and then
    `config.data.normalization_percentile`; neither is declared, so it raised on
    the gate before reaching the value. The canonical knobs are
    `normalization_type` (a closed Literal naming both percentile variants).

    NOTE: this asserts schema shape only. `rescale_percentiles` is checked here
    for validity, NOT because inference reads it -- it no longer does, and no
    training code ever did (see
    ``TestInferenceNormalizesExactlyAsTrainingDoes``)."""
    from spectramr.config.schemas.data import DataConfigSchema

    cfg = DataConfigSchema()
    assert cfg.processing.normalization_type in {
        "none",
        "standard",
        "minmax",
        "percentile",
        "robust_percentile",
        "scalar",
    }
    lo, hi = cfg.processing.rescale_percentiles
    assert 0.0 <= lo <= hi <= 100.0
    # The two literals the gate now tests for really are in the Literal set.
    for variant in ("percentile", "robust_percentile"):
        assert DataConfigSchema(
            processing={"normalization_type": variant}
        ).processing.normalization_type == variant


class TestManifestTestSplitRoute:
    """``--from-manifest-test-split`` is removed: the held-out test set has one owner.

    It selected ``split_hint == "test"`` records from the paired manifest, ignoring the
    config-owned partition that trained the arm. The campaign test pass (``infer --test-split``)
    is the one route, and the old flag raises pointing to it.
    """

    def test_from_manifest_test_split_flag_raises(self, capsys) -> None:
        from spectramr.cli.app import build_parser

        with pytest.raises(SystemExit):
            build_parser().parse_args(
                ["infer", "--config", "c.yaml", "--checkpoint", "m.pt", "--from-manifest-test-split"]
            )
        assert "--test-split" in capsys.readouterr().err

    def test_pipeline_no_longer_takes_the_flag(self) -> None:
        import inspect

        from spectramr.pipelines.infer import run_inference_pipeline

        assert "from_manifest_test_split" not in inspect.signature(run_inference_pipeline).parameters


class TestInferBuildsThroughTheCanonicalBuilder:
    """Inference must construct models the way training does.

    ``infer`` used to call ``ModelFactory.create_model(config.model)``. Handed a
    bare ``ModelConfigSchema``, that selected a branch resolving a strict subset
    of the builder's config->kwargs work: no ``acceleration_config``, no
    ``kspace_log_scaled``, none of the ``ModelConfigSchema`` sweep. The model was
    built differently from the one the same YAML trains, and nothing said so.

    ``ModelBuilder`` is imported function-locally in ``infer_model.py`` (torch import
    cost), so the module-level binding these tests can see is
    ``weights``; the builder itself is pinned by source guard, the
    idiom this module already uses for ``_load_input`` and the device contract.
    """

    @staticmethod
    def _infer_src() -> str:
        from pathlib import Path

        return (
            Path(__file__).resolve().parents[3]
            / "src/spectramr/pipelines/infer_model.py"
        ).read_text()

    def test_pipeline_no_longer_calls_the_config_sniffing_factory(self) -> None:
        """AST, not grep: the retired call must be gone from the *code*.

        A text search also matches the comment that explains what was replaced,
        so it would force the explanation out of the file to stay green. Parsing
        asks the question actually being asked -- is there a call to it?
        """
        import ast

        tree = ast.parse(self._infer_src())
        called = {
            node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute | ast.Name)
        }
        assert "create_model" not in called, (
            "infer_model.py still routes through ModelFactory.create_model, which "
            "resolves a strict subset of the builder's kwargs"
        )
        assert "get_model_factory" not in called

        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        assert "get_model_factory" not in imported

    def test_pipeline_builds_through_model_builder(self) -> None:
        assert "ModelBuilder(config, device_obj)" in self._infer_src()

    def test_pipeline_binds_the_one_weight_reader(self) -> None:
        from spectramr.pipelines import infer_model

        assert infer_model.weights.__module__ == "spectramr.infrastructure.checkpointing.restore"

    def test_pipeline_loads_the_scored_part_exactly(self) -> None:
        """Predict loads the part validation graded, all of it: one exact load, no partial."""
        import ast

        calls = [
            node
            for node in ast.walk(ast.parse(self._infer_src()))
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "weights"
        ]
        assert len(calls) == 1
        assert ast.unparse(calls[0].args[1]) == "part"
        from spectramr.pipelines import infer

        assert "part=part or scored_part(config)" in inspect.getsource(infer.open_model)
        assert [k.value.value for k in calls[0].keywords if k.arg == "policy"] == ["exact"]

    def test_scored_part_is_the_ema_shadow_only_when_the_arm_trains_one(self) -> None:
        from types import SimpleNamespace

        from spectramr.pipelines.infer import scored_part

        assert scored_part(SimpleNamespace(ema=SimpleNamespace(enabled=True))) == "ema"
        assert scored_part(SimpleNamespace(ema=SimpleNamespace(enabled=False))) == "generator"
        assert scored_part(SimpleNamespace(ema=None)) == "generator"


class TestAccelerationConfigReachesTheModel:
    """The silent half of #1306, pinned on the arm that exhibits it.

    #1306 is the loud symptom -- a hard raise on the 12 ``kspace_filling`` arms
    that set ``output_kspace_clip_ratio``. The quiet symptom reaches all 58 arms
    in the cohort: every one declares ``undersampling:`` and every one is
    ``kspace_cold_diffusion``, one of exactly two generators whose ``__init__``
    accepts ``acceleration_config``. Without it the constructor falls back to
    ``resolve_undersampling_kwargs({}, {})``, so inference reconstructs with a
    **different ACS band than training used** -- and reports success.

    The numbers come from the arm, never from class defaults: the two assertions
    below are a sensitivity pair, so the declared value cannot silently coincide
    with the fallback and make the test vacuous.
    """

    ARM = (
        "experiments/inprogress/kspace_filling/attention_shootout/experiment_11_attention_none.yaml"
    )

    def _config(self):
        from pathlib import Path

        import pytest as _pytest

        from spectramr.config.settings import TrainingSettings

        arm = Path(__file__).resolve().parents[3] / self.ARM
        if not arm.is_file():
            _pytest.skip(f"cohort arm not present at {self.ARM}")
        return TrainingSettings.from_yaml(str(arm))

    def test_builder_injects_the_declared_acs_band_not_the_default(self) -> None:
        import torch

        from spectramr.infrastructure.training.builders.model_builder import (
            ModelBuilder,
        )
        from spectramr.models.diffusion.kspace_process import (
            resolve_undersampling_kwargs,
        )

        config = self._config()
        declared = config.undersampling.center_fraction
        fallback = resolve_undersampling_kwargs({}, {})["center_fraction"]

        # Sensitivity guard: if these ever coincide the assertion below stops
        # discriminating and must be re-anchored on a different arm.
        assert declared != fallback, (
            f"arm's center_fraction ({declared}) equals the no-config fallback "
            f"({fallback}); this test can no longer detect the drop"
        )

        generator = (
            ModelBuilder(config, torch.device("cpu"))
            .build_generator()
            .validate()
            .build()["generator"]
        )
        assert generator.center_fraction == declared, (
            f"acceleration_config did not reach the model: got "
            f"{generator.center_fraction}, arm declares {declared}"
        )

    def test_builder_injects_kspace_log_scaled_from_the_processing_ssot(self) -> None:
        """The #1306 raise itself: set clip ratio + absent flag == ValueError."""
        import torch

        from spectramr.infrastructure.training.builders.model_builder import (
            ModelBuilder,
        )

        config = self._config()
        generator = (
            ModelBuilder(config, torch.device("cpu"))
            .build_generator()
            .validate()
            .build()["generator"]
        )
        assert generator._output_kspace_clip_ratio is not None, (
            "arm no longer sets output_kspace_clip_ratio; #1306 needs it"
        )
        from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec

        compressed = KSpaceNormalizationSpec.from_data_config(config.data).log_compressed
        assert generator._kspace_log_scaled is compressed, (
            "kspace_log_scaled must mirror KSpaceNormalizationSpec.log_compressed"
        )


# ---------------------------------------------------------------------------
# Train/infer preprocessing parity (PR2 item 6)
# ---------------------------------------------------------------------------


class TestInferEmitsTheReportArtifactContract:
    """`report` is artifact-driven, so `infer` writing nothing is what blocked it.

    These pin the three things that make the report verb usable after a
    prediction run: the metric set matches the run it describes, every case is
    offered to the evaluator, and the artifacts exist before the figures that
    read them are drawn.
    """

    ARM = (
        "experiments/inprogress/kspace_filling/attention_shootout/experiment_11_attention_none.yaml"
    )

    def _metrics_block(self):
        import yaml

        from spectramr.config.schemas.metrics import MetricsConfigSchema

        path = Path(__file__).resolve().parents[3] / self.ARM
        if not path.exists():
            pytest.skip(f"cohort arm not present: {self.ARM}")
        raw = yaml.safe_load(path.read_text())
        return MetricsConfigSchema(**(raw.get("metrics") or {}))

    def test_declared_set_is_resolved_by_the_selector_training_uses(self):
        """The anti-divergence guard.

        If `infer` grew its own resolver, a report could name a different metric
        set than the training run it is compared against, and nothing would fail.
        """
        from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
            MetricsMixin,
        )
        from spectramr.pipelines import infer as infer_mod

        block = self._metrics_block()
        expected = MetricsMixin._extract_metrics_from_config(MetricsMixin(), block)
        got = infer_mod._declared_metrics(SimpleNamespace(metrics=block))
        assert got == expected
        assert got, "an empty declared set would make this assertion vacuous"

    def test_the_selector_is_reached_without_constructing_the_mixin(self, monkeypatch):
        """A bare ``MetricsMixin()`` in a pipeline makes the mixin live by direct call."""
        from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
            MetricsMixin,
        )
        from spectramr.pipelines import infer as infer_mod

        def _refuse(self, *args, **kwargs):
            raise AssertionError("infer constructed MetricsMixin")

        monkeypatch.setattr(MetricsMixin, "__init__", _refuse)
        assert infer_mod._declared_metrics(SimpleNamespace(metrics=self._metrics_block()))

    def test_the_cohort_arm_declares_only_full_reference_metrics(self):
        """Records why this arm's report shows skips rather than numbers.

        Not a defect of the evaluator: nothing on the inference path constructs
        the reference these five need. If a future change makes one of them
        reference-free, this test says so out loud instead of the behaviour
        changing silently.
        """
        from spectramr.core.metrics.registry import MetricsRegistry
        from spectramr.pipelines import infer as infer_mod

        declared = infer_mod._declared_metrics(SimpleNamespace(metrics=self._metrics_block()))
        assert all(MetricsRegistry.requires_reference(m) for m in declared), {
            m: MetricsRegistry.requires_reference(m) for m in declared
        }


    def test_artifacts_are_written_before_the_reporting_hook_draws(self):
        """The F10 ordering lesson, applied to the verb that just gained the hook.

        `train.py` emitted `run_summary.json` *after* calling the hook, so two
        figures that read it soft-skipped at training time and appeared only if
        `report` was re-run by hand. Re-introducing that here would recreate the
        exact "same run, different figures" divergence in the new entry point.
        """
        import inspect

        from spectramr.pipelines import infer as infer_mod

        src = inspect.getsource(infer_mod.run_inference_pipeline)
        write_at = src.find("evaluator.write(")
        summary_at = src.find("write_inference_run_summary(")
        hook_at = src.find("maybe_run_reporting(")
        assert write_at != -1 and summary_at != -1 and hook_at != -1, (
            "the artifact/report wiring is gone from run_inference_pipeline"
        )
        assert write_at < hook_at, "final_eval.json must exist before figures draw"
        assert summary_at < hook_at, "run_summary.json must exist before figures draw"

    def test_results_carry_both_computed_and_skipped_metrics(self):
        """The docstring promises "metrics"; a skip must not read as absence."""
        import inspect

        from spectramr.pipelines import infer as infer_mod

        src = inspect.getsource(infer_mod.run_inference_pipeline)
        assert 'results["metrics"]' in src
        assert 'results["metrics_skipped"]' in src


# ---------------------------------------------------------------------------
# physics.data_consistency.apply_at_predict: what the pipeline attaches
# ---------------------------------------------------------------------------


class TestPredictAcquiredLines:
    """A line-axis arm gets its acquired support from the file's ISMRMRD limits (#2572)."""

    HEADER = (
        '<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD"><encoding><encodingLimits>'
        "<kspace_encoding_step_1><minimum>1</minimum><maximum>6</maximum>"
        "</kspace_encoding_step_1></encodingLimits></encoding></ismrmrdHeader>"
    )

    @classmethod
    def _h5(cls, tmp_path, header: str | None):
        from tests.utils import h5_fixture as h5fx

        p = tmp_path / "scan.h5"
        with h5fx.File(p, "w") as f:
            f["kspace"] = [0.0]
            if header is not None:
                f["ismrmrd_header"] = header
        return p

    def test_an_arm_without_a_line_axis_is_untouched_and_never_opens_the_file(self, tmp_path):
        from spectramr.pipelines import infer as infer_mod

        for strategy in (SimpleNamespace(), SimpleNamespace(acquisition_line_dim=None)):
            assert (
                infer_mod._predict_acquired_lines(
                    strategy, tmp_path / "never_read.h5", torch.zeros(2, 2, 8, 8)
                )
                is None
            )

    @pytest.mark.parametrize(("dim", "rows"), [(-2, 8), (-1, 8)])
    def test_the_support_is_the_header_range_for_every_row(self, tmp_path, dim, rows):
        from spectramr.pipelines import infer as infer_mod

        p = self._h5(tmp_path, self.HEADER)
        lines = infer_mod._predict_acquired_lines(
            SimpleNamespace(acquisition_line_dim=dim), p, torch.zeros(3, 2, 8, 8)
        )
        assert tuple(lines.shape) == (3, rows)
        assert lines[0].nonzero().flatten().tolist() == [1, 2, 3, 4, 5, 6]

    def test_an_m4raw_count_header_resolves_through_the_data_lines(self, tmp_path):
        """maximum is the COUNT (4); the file's data occupies columns 2..5, which is the support."""
        from spectramr.pipelines import infer as infer_mod

        header = self.HEADER.replace("<minimum>1</minimum>", "<minimum>0</minimum>").replace(
            "<maximum>6</maximum>", "<maximum>4</maximum>"
        )
        p = self._h5(tmp_path, header)
        tensor = torch.zeros(3, 2, 8, 8)
        tensor[..., 2:6] = 1.0
        lines = infer_mod._predict_acquired_lines(
            SimpleNamespace(acquisition_line_dim=-1), p, tensor
        )
        assert tuple(lines.shape) == (3, 8)
        assert lines[0].nonzero().flatten().tolist() == [2, 3, 4, 5]

    def test_missing_limits_raise_naming_file_and_key(self, tmp_path):
        from spectramr.data.ismrmrd_limits import EncodingLimitsUnavailableError
        from spectramr.pipelines import infer as infer_mod

        p = self._h5(tmp_path, None)
        with pytest.raises(EncodingLimitsUnavailableError, match=r"scan\.h5.*ismrmrd_header"):
            infer_mod._predict_acquired_lines(
                SimpleNamespace(acquisition_line_dim=-2), p, torch.zeros(1, 2, 8, 8)
            )


class TestInferRefusesArmsWhoseInputIsBuiltInTheTrainingStep:
    """SSDU and EI feed the network ``A^H y``; ``infer`` has no builder for it (planted arms)."""

    _SS = Path("experiments/inprogress/self_supervised")

    @pytest.mark.parametrize(
        "arm",
        ["ssdu_m4raw_r4", "robust_ssdu_m4raw_r4", "ei_multicoil_m4raw_r4", "ei_unet_m4raw_r4"],
    )
    def test_the_arm_is_refused_with_a_named_reason(self, arm):
        from spectramr.config.settings import TrainingSettings
        from spectramr.pipelines.infer import _refuse_unservable_strategy

        config = TrainingSettings.from_yaml(str(self._SS / f"{arm}.yaml"))
        with pytest.raises(ConfigurationError, match="infer cannot serve"):
            _refuse_unservable_strategy(config)

    def test_an_image_domain_n2n_arm_is_not_refused(self):
        from spectramr.config.settings import TrainingSettings
        from spectramr.pipelines.infer import _refuse_unservable_strategy

        config = TrainingSettings.from_yaml(
            "experiments/inprogress/n2n/n2n_a_r2r_single_ex_m4raw.yaml"
        )
        _refuse_unservable_strategy(config)


class TestInferRefusesLearnedSamplingArms:
    """These models were trained on undersampled inputs that ``infer`` does not build."""

    _ARMS: ClassVar[dict] = {
        "loupe": ("learnable_acquisition/exp_loupe_8x_brain", "undersampling", "adaptive"),
        "pilot": ("learnable_acquisition/exp_pilot_8x_brain", None, None),
        "scas": ("efficiency/exp_scas_8x_brain", None, None),
        "bald": ("active_acquisition/exp_bald_8x_brain", "acquisition", "active"),
    }

    @staticmethod
    def _config(arm: str):
        from spectramr.config.settings import TrainingSettings

        return TrainingSettings.from_yaml(f"experiments/inprogress/{arm}.yaml")

    @pytest.mark.parametrize("name", sorted(_ARMS))
    def test_the_arm_is_refused_with_a_named_reason(self, name):
        from spectramr.pipelines.infer import _refuse_unservable_strategy

        with pytest.raises(ConfigurationError, match=r"infer cannot serve.*fully sampled input"):
            _refuse_unservable_strategy(self._config(self._ARMS[name][0]))

    @pytest.mark.parametrize("name", ["bald", "loupe"])
    def test_a_disabled_sampler_leaves_a_plain_reconstruction_arm(self, name):
        from spectramr.pipelines.infer import _refuse_unservable_strategy

        arm, block, key = self._ARMS[name]
        config = self._config(arm)
        outer = getattr(config, block)
        off = getattr(outer, key).model_copy(update={"enabled": False})
        _refuse_unservable_strategy(
            config.model_copy(update={block: outer.model_copy(update={key: off})})
        )


def _contrast_config(model_type: str, num_contrasts: int, dataset_type: str, contrast_map=None):
    return SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, model_kwargs={"num_contrasts": num_contrasts}),
        data=SimpleNamespace(
            dataset_type=dataset_type,
            multi_contrast=SimpleNamespace(contrast_map=contrast_map or {}),
        ),
    )


def test_predict_reads_the_m4raw_contrast_from_the_file_name() -> None:
    from spectramr.pipelines.infer import _predict_contrast

    cfg = _contrast_config("kspace_cold_diffusion", 3, "m4raw")
    out = _predict_contrast(cfg, Path("m4raw_FLAIR_rep1.h5"), None)
    assert out is not None and out.tolist() == [2]


def test_predict_refuses_a_contrast_model_it_cannot_condition() -> None:
    from spectramr.pipelines.infer import _predict_contrast

    cfg = _contrast_config("kspace_cold_diffusion", 2, "kspace", {"CORPD_FBK": 0, "CORPDFS_FBK": 1})
    with pytest.raises(ConfigurationError, match="--contrast-idx"):
        _predict_contrast(cfg, Path("file1000123.h5"), None)
    assert _predict_contrast(cfg, Path("file1000123.h5"), 1).tolist() == [1]


def test_predict_contrast_is_not_asked_of_other_model_types() -> None:
    from spectramr.pipelines.infer import _predict_contrast

    cfg = _contrast_config("some_gan", 3, "m4raw")
    assert _predict_contrast(cfg, Path("a_T1.h5"), None) is None
    with pytest.raises(ConfigurationError):
        _predict_contrast(cfg, Path("a_T1.h5"), 1)


class _ConditionedGenerator(torch.nn.Module):
    def forward(self, x, contrast_idx=None):
        return x


def _conditioned_config(model_type: str = "hypernetwork_contrast"):
    return SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, model_kwargs={}),
        data=SimpleNamespace(
            dataset_type="m4raw",
            multi_contrast=SimpleNamespace(
                enabled=True, contrast_map={"T1": 0, "T2": 1, "FLAIR": 2}, acquisition_params=[]
            ),
        ),
    )


def test_predict_refuses_a_strategy_that_drops_contrast_conditioning() -> None:
    from spectramr.pipelines.infer import _predict_conditioning

    with pytest.raises(ConfigurationError, match="unconditioned output"):
        _predict_conditioning(
            _conditioned_config(), _ConditionedGenerator(), object(), Path("a_T2.h5"), None
        )


def test_reconstruction_predict_feeds_the_contrast_to_the_forward() -> None:
    from spectramr.infrastructure.inference.reconstruction_inference_strategy import (
        ReconstructionInferenceStrategy,
    )
    from spectramr.pipelines.infer import _predict_conditioning

    seen: dict = {}

    class _Recording(_ConditionedGenerator):
        def forward(self, x, contrast_idx=None):
            seen["contrast_idx"] = contrast_idx
            return x

    model = _Recording()
    strategy = SimpleNamespace(forwards_contrast_conditioning=True)
    cond = _predict_conditioning(_conditioned_config(), model, strategy, Path("a_T2.h5"), None)
    assert cond is not None and cond["contrast_idx"].tolist() == [1]
    runner = object.__new__(ReconstructionInferenceStrategy)
    runner.model = model
    ReconstructionInferenceStrategy.run_inference(runner, torch.zeros(1, 1, 4, 4), **cond)
    assert seen["contrast_idx"].tolist() == [1]


def test_cold_diffusion_contrast_stays_with_its_own_resolver() -> None:
    from spectramr.pipelines.infer import _predict_conditioning

    cfg = _conditioned_config("kspace_cold_diffusion")
    assert _predict_conditioning(cfg, _ConditionedGenerator(), object(), Path("a.h5"), None) is None


class TestReferenceConditionedArmsAreRefusedAtPredict:
    """Predict has no source-contrast input, so a reference-conditioned arm stops before any build."""

    @staticmethod
    def _config(reference_channels):
        kwargs = {} if reference_channels is None else {"reference_channels": reference_channels}
        return SimpleNamespace(model=SimpleNamespace(model_kwargs=kwargs))

    def test_a_reference_conditioned_arm_is_refused(self):
        """PLANTED: it used to load the checkpoint and raise inside prepend_reference."""
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.pipelines.infer import _refuse_reference_conditioned

        with pytest.raises(ConfigurationError, match="reference_channels=8"):
            _refuse_reference_conditioned(self._config(8))

    @pytest.mark.parametrize("channels", [None, 0])
    def test_an_unconditioned_arm_passes(self, channels):
        from spectramr.pipelines.infer import _refuse_reference_conditioned

        _refuse_reference_conditioned(self._config(channels))

    def test_the_refusal_runs_before_the_paradigm_is_resolved(self):
        import inspect

        from spectramr.pipelines import infer

        src = inspect.getsource(infer)
        assert src.index("_refuse_reference_conditioned(config)") < src.index(
            "paradigm = _resolve_inference_paradigm(config)"
        )




class _FakeStrategy:
    """The strategy surface the route reads, with a forward that returns its input."""

    predict_dc = None
    owns_kspace_normalization = False
    acquisition_line_dim = None
    rung_process = None

    def __init__(self, owner: bool = False):
        self.owns_kspace_normalization = owner
        self.calls: list[dict] = []

    def infer_single(self, x, **kwargs):
        self.calls.append(dict(kwargs))
        return x

    def settings_kwargs(self, settings):
        return {}

    def sample_kwargs(self, batch):
        return {}

    def draw_provenance(self):
        return None

    def loader_input_channels(self, model_in_channels):
        return model_in_channels

    def predict_dc_provenance(self):
        return {"apply_at_predict": False}


def _n2n_settings():
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.from_yaml(Path("experiments/inprogress/n2n/n2n_b_rep_pair_m4raw.yaml"))


class TestInferRoutesThroughTheDirector:
    """``run_inference_pipeline`` reads its inputs through the director, and nowhere else."""

    def test_cli_path_builds_through_the_director(self, monkeypatch, tmp_path):
        import spectramr.domain.workflows as workflows
        import spectramr.infrastructure.training.builders.model_builder as mb
        from spectramr.pipelines import infer as infer_mod
        from spectramr.pipelines import infer_model as model_mod

        settings = _n2n_settings()
        strategy = _FakeStrategy()
        spy_calls: list[dict] = []
        input_file = tmp_path / "2022_T1B01.h5"
        input_file.write_bytes(b"")

        class _Built:
            def build_generator(self):
                return self

            def validate(self):
                return self

            def build(self):
                return {"generator": torch.nn.Identity()}

        def _route(config, input_paths, **kwargs):
            spy_calls.append({"paths": list(input_paths), **kwargs})
            predict = kwargs["predict"]
            predict(torch.zeros(1, 2, 4, 4), {"source_path": [str(input_file)]})
            return {
                "outputs": [str(tmp_path / "2022_T1B01_output.nii.gz")],
                "input_sampling": "acquired",
                "output_format": "nifti",
                "loader_mask": "file",
                "normalization_owner": None,
                "kspace_denormalized": False,
                "pre_model": [],
                "num_slices": 1,
                "volume_feed": ["whole"],
                "chunk_size": 2,
                "num_volumes": 1,
                "index_path": str(tmp_path / "inference_index.json"),
                "data_plane": {"plane_spec_digest": "0" * 64},
                "ood_gate": {"present": False},  # the director always returns it (U9)
                "imported_inputs": [],
                "canonical_orientation": False,
                "dicom_series": [],
            }

        monkeypatch.setattr(workflows, "enforce_pipeline_maturity_for_config", lambda *a, **k: None)
        monkeypatch.setattr(infer_mod, "_describe_inference_source", lambda *a, **k: {"path": "x", "kind": "yaml"})
        monkeypatch.setattr(infer_mod, "_refuse_unservable_strategy", lambda config: None)
        monkeypatch.setattr(infer_mod, "_refuse_reference_conditioned", lambda config: None)
        monkeypatch.setattr(model_mod, "weights", lambda *a, **k: None)
        monkeypatch.setattr(model_mod, "apply_checkpoint_quantization", lambda *a, **k: False)  # no ckpt file
        monkeypatch.setattr(infer_mod, "maybe_run_reporting", lambda *a, **k: None)
        monkeypatch.setattr(infer_mod, "run_infer_through_director", _route)
        monkeypatch.setattr(mb, "ModelBuilder", lambda config, device: _Built())
        monkeypatch.setattr(
            model_mod.InferenceStrategyFactory, "create", staticmethod(lambda *a, **k: strategy)
        )
        from spectramr.data.chain import signature as sig

        monkeypatch.setattr(sig, "enforce_train_infer_parity", lambda config, sig_: "0" * 64)
        from spectramr.infrastructure.checkpointing import restore

        monkeypatch.setattr(restore, "read_transform_signature", lambda path: None)

        result = infer_mod.run_inference_pipeline(
            config_path=None,
            checkpoint_path=tmp_path / "ckpt.pt",
            input_path=input_file,
            output_path=tmp_path / "out",
            device="cpu",
            settings=settings,
        )

        (call,) = spy_calls
        assert call["paths"] == [input_file]
        assert call["owns_normalization"] is False
        assert call["output_dir"] == tmp_path / "out"
        assert result["pipeline_version"] == infer_mod.INFER_PIPELINE_VERSION == 2
        assert result["outputs"] == [str(tmp_path / "2022_T1B01_output.nii.gz")]
        assert result["output_intensity"]["writer"] == "director"
        assert result["output_intensity"]["format"] == "nifti"
        assert result["input_routing"]["input_sampling"] == "acquired"
        assert result["input_routing"]["chunk_size"] == 2
        assert strategy.calls == [{}], "the strategy's forward is the per-batch predict"

    def test_unserved_features_raise_before_any_file_is_read(self):
        from spectramr.pipelines import infer as infer_mod

        settings = _n2n_settings()
        with pytest.raises(ConfigurationError, match="--acceleration"):
            infer_mod.refuse_unserved_at_predict(settings, _FakeStrategy(), 2.0)

        dc = _FakeStrategy()
        dc.predict_dc = object()
        with pytest.raises(ConfigurationError, match="apply_at_predict"):
            infer_mod.refuse_unserved_at_predict(settings, dc, None)

        with pytest.raises(ConfigurationError, match="recorrupted_inference"):
            infer_mod.refuse_unserved_at_predict(_arm_r2r(), _FakeStrategy(), None)

    @staticmethod
    def _whitened(settings):
        from spectramr.config.schemas.data import CoilWhiteningConfigSchema

        coils = settings.data.coils.model_copy(
            update={"whitening": CoilWhiteningConfigSchema(enabled=True)}
        )
        return settings.model_copy(update={"data": settings.data.model_copy(update={"coils": coils})})

    def test_a_whitened_arm_needs_a_strategy_that_unwhitens(self):
        from spectramr.pipelines import infer as infer_mod

        settings = self._whitened(_n2n_settings())
        with pytest.raises(ConfigurationError, match="back to raw coils"):
            infer_mod.refuse_unserved_at_predict(settings, _FakeStrategy(), None)
        unwhitening = _FakeStrategy()
        unwhitening.unwhitens_coils = True
        infer_mod.refuse_unserved_at_predict(settings, unwhitening, None)
        assert infer_mod._kspace_provenance(settings, True)["coil_whitening"]["enabled"] is True
        assert infer_mod._kspace_provenance(settings, True)["kspace_scale_source"] == "loader"

    def test_the_batch_unwhitener_reaches_the_strategy(self, tmp_path):
        from spectramr.pipelines import infer as infer_mod

        strategy = _FakeStrategy(owner=True)
        predict = infer_mod._batch_predictor(
            _n2n_settings(), _ChannelModel(in_channels=2), strategy, torch.device("cpu"),
            multi_stage=False, contrast_idx=None, rungs=RungServer(None, None),
        )
        unwhitener = torch.eye(1, dtype=torch.complex64).unsqueeze(0)
        batch = {"source_path": [str(tmp_path / "x.h5")], "coil_unwhitener": unwhitener}
        predict(torch.ones(1, 2, 4, 4), batch)
        (kwargs,) = strategy.calls
        assert torch.equal(kwargs["coil_unwhitener"], unwhitener)

    def test_a_channel_mismatch_raises_naming_the_config(self, tmp_path):
        from spectramr.domain.exceptions import DimensionMismatchError
        from spectramr.pipelines import infer as infer_mod

        model = _ChannelModel(in_channels=2)
        predict = infer_mod._batch_predictor(
            _n2n_settings(), model, _FakeStrategy(), torch.device("cpu"),
            multi_stage=False, contrast_idx=None, rungs=RungServer(None, None),
        )
        batch = {"source_path": [str(tmp_path / "x.h5")]}
        with pytest.raises(DimensionMismatchError, match="accepts 2"):
            predict(torch.zeros(1, 3, 4, 4), batch)

    def test_a_matching_batch_reaches_the_strategy_once_per_call(self, tmp_path):
        from spectramr.pipelines import infer as infer_mod

        strategy = _FakeStrategy(owner=True)
        predict = infer_mod._batch_predictor(
            _n2n_settings(), _ChannelModel(in_channels=2), strategy, torch.device("cpu"),
            multi_stage=False, contrast_idx=None, rungs=RungServer(None, None),
        )
        batch = {"source_path": [str(tmp_path / "x.h5")], "kspace_scale": torch.tensor([0.5])}
        out = predict(torch.ones(1, 2, 4, 4), batch)
        assert torch.equal(out, torch.ones(1, 2, 4, 4))
        (kwargs,) = strategy.calls
        assert torch.equal(kwargs["kspace_scale"], torch.tensor([0.5]))

    def test_per_file_values_are_resolved_once_per_volume_not_per_chunk(self, tmp_path, monkeypatch):
        from spectramr.infrastructure.inference import predict_rung
        from spectramr.pipelines import infer as infer_mod

        seen: dict[str, list[str]] = {"mask": [], "conditioning": [], "contrast": []}

        def spy(name, value):
            def fn(*args):
                path = next(a for a in args if isinstance(a, Path))
                seen[name].append(path.name)
                return value
            return fn

        monkeypatch.setattr(predict_rung, "resolve_predict_rung", spy("mask", None))
        monkeypatch.setattr(infer_mod, "_predict_conditioning", spy("conditioning", None))
        monkeypatch.setattr(infer_mod, "_predict_contrast", spy("contrast", None))
        strategy = _FakeStrategy()
        strategy.rung_process = object()
        predict = infer_mod._batch_predictor(
            _n2n_settings(), _ChannelModel(in_channels=2), strategy, torch.device("cpu"),
            multi_stage=False, contrast_idx=None,
            rungs=predict_rung.RungServer(strategy, None),
        )
        for name, chunks in (("a.h5", 3), ("b.h5", 2)):
            for _ in range(chunks):
                predict(torch.ones(2, 2, 4, 4), {"source_path": [str(tmp_path / name)]})
        assert seen == {key: ["a.h5", "b.h5"] for key in seen}
        assert len(strategy.calls) == 5

    def test_a_multi_stage_strategy_takes_no_per_file_kwargs(self, tmp_path):
        from spectramr.pipelines import infer as infer_mod

        strategy = _FakeStrategy(owner=True)
        predict = infer_mod._batch_predictor(
            _n2n_settings(), _ChannelModel(in_channels=2), strategy, torch.device("cpu"),
            multi_stage=True, contrast_idx=None, rungs=RungServer(None, None),
        )
        with pytest.raises(ConfigurationError, match="multi-stage"):
            predict(torch.ones(1, 2, 4, 4), {"source_path": [str(tmp_path / "x.h5")],
                                             "kspace_scale": torch.tensor([1.0])})

    def test_the_private_reader_and_its_helpers_are_gone(self):
        from spectramr.pipelines import infer as infer_mod

        for name in (
            "_load_input",
            "_reshape_to_batch",
            "_normalize_like_training",
            "_adapt_channels",
            "_preprocess_tensor",
            "_get_model_channels",
            "_save_output",
            "SavedOutput",
            "_process_all_files",
            "_process_single_file",
            "_volume_kspace_scale",
            "_predict_dc_inputs",
            "_dc_batch_kwargs",
        ):
            assert not hasattr(infer_mod, name), name


class _ChannelModel(torch.nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        return x


def _arm_r2r():
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.from_yaml(
        Path("experiments/inprogress/n2n/n2n_a_r2r_single_ex_m4raw.yaml")
    )


class TestWrittenDomain:
    """A declared k-space output is inverse-transformed to magnitude; an image output is untouched."""

    @staticmethod
    def _step(monkeypatch, output_is_kspace: bool, tier: int = 1):
        import spectramr.infrastructure.training.utils.domain_inference as dom
        from spectramr.pipelines import infer as infer_mod

        domain = "kspace" if output_is_kspace else "image"
        monkeypatch.setattr(
            dom, "resolve_output_domain", lambda cfg: dom.OutputDomainDecision(domain, tier)
        )
        return infer_mod._written_domain(SimpleNamespace())

    def test_image_output_has_no_step(self, monkeypatch) -> None:
        finalize, kspace = self._step(monkeypatch, output_is_kspace=False)
        assert finalize is None and kspace is False

    def test_kspace_output_is_inverse_transformed_to_magnitude(self, monkeypatch) -> None:
        from spectramr.infrastructure.physics.fft_ops import ifft2c

        finalize, kspace = self._step(monkeypatch, output_is_kspace=True)
        assert kspace is True
        out = torch.randn(1, 4, 8, 8)
        expected = ifft2c(
            torch.view_as_complex(out.permute(0, 2, 3, 1).contiguous().view(1, 8, 8, 2, 2))
            .permute(0, 3, 1, 2)
        ).abs().pow(2).sum(dim=1, keepdim=True).sqrt()
        torch.testing.assert_close(finalize(out), expected)

    def test_odd_channel_declared_kspace_output_raises(self, monkeypatch) -> None:
        finalize, _ = self._step(monkeypatch, output_is_kspace=True)
        with pytest.raises(ValueError, match="even count"):
            finalize(torch.randn(1, 3, 8, 8))

    def test_odd_channel_guessed_kspace_output_is_saved_as_image(self, monkeypatch, caplog) -> None:
        out = torch.randn(1, 1, 8, 8)
        finalize, _ = self._step(monkeypatch, output_is_kspace=True, tier=6)
        with caplog.at_level("WARNING", logger="spectramr.pipelines.infer"):
            assert torch.equal(finalize(out), out)
        assert "model.target_domain" in caplog.text


def test_a_residual_mode_is_refused_at_predict_before_anything_loads(tmp_path):
    """Stage A members are a validation deliverable; predict support is deferred, loudly."""
    from spectramr.config.schemas.validation import ValidationSamplingConfigSchema
    from spectramr.pipelines import infer as infer_mod

    settings = _n2n_settings()
    sampling = ValidationSamplingConfigSchema(
        enable_multistep_cold=True, ensemble_samples=2, residual={"mode": "calibrated_gaussian"}
    )
    validation = settings.validation.model_copy(update={"sampling": sampling})
    settings = settings.model_copy(update={"validation": validation})
    with pytest.raises(ConfigurationError, match="served by validation only"):
        # CPU dictated explicitly: the device is resolved before the refusal (non-negotiable 9b).
        infer_mod.run_inference_pipeline(
            None,
            tmp_path / "missing.pt",
            tmp_path / "in",
            tmp_path / "out",
            settings=settings,
            device="cpu",
        )


def test_plain_infer_refuses_the_test_pass_kspace_export():
    """validation.export_kspace is read by the held-out test pass; predict would drop it."""
    from spectramr.pipelines import infer as infer_mod

    settings = _n2n_settings()
    validation = settings.validation.model_copy(
        update={"export_kspace": True, "per_batch_rows": True}
    )
    settings = settings.model_copy(update={"validation": validation})
    with pytest.raises(ConfigurationError, match="export_kspace"):
        infer_mod.refuse_unserved_at_predict(settings, _FakeStrategy(), None)


_LITERAL_SCALE_SOURCE = re.compile(r"""["']kspace_scale_source["']\s*:\s*["']""")


def test_every_scale_source_stamp_spells_the_one_vocabulary() -> None:
    """One owner (``KSpaceScaleSource``): no writer under src/ stamps a string literal."""
    import spectramr
    from spectramr.pipelines.infer import KSpaceScaleSource

    src = Path(spectramr.__file__).resolve().parent
    writers = [p for p in src.rglob("*.py") if _LITERAL_SCALE_SOURCE.search(p.read_text())]
    assert writers == []
    planted = '"kspace_scale_source": "input" if norm is not None else None,'
    assert _LITERAL_SCALE_SOURCE.search(planted), "the scan must flag a literal writer"
    assert {s.value for s in KSpaceScaleSource} == {"loader"}


def test_the_inference_run_summary_records_which_data_backend_ran() -> None:
    import inspect

    from spectramr.pipelines import infer

    src = inspect.getsource(infer)
    summary_at = src.find("write_inference_run_summary(")
    assert '"io_backend": io_backend_provenance(str(device_obj))' in src[summary_at:]
    assert '"data_backend"' not in src[summary_at:]


def test_the_inference_run_summary_records_which_writer_backend_ran() -> None:
    import inspect

    from spectramr.pipelines import infer

    src = inspect.getsource(infer)
    summary_at = src.find("write_inference_run_summary(")
    assert '"writer_backend": writer_backend_provenance()' in src[summary_at:]


def test_the_inference_run_summary_records_which_poisson_mask_backend_ran() -> None:
    import inspect

    from spectramr.pipelines import infer

    src = inspect.getsource(infer)
    summary_at = src.find("write_inference_run_summary(")
    assert '"poisson_mask_backend": poisson_backend_provenance()' in src[summary_at:]


def test_the_inference_run_summary_records_which_reader_backend_ran() -> None:
    import inspect

    from spectramr.pipelines import infer

    src = inspect.getsource(infer)
    summary_at = src.find("write_inference_run_summary(")
    assert '"reader_backend": reader_backend_provenance()' in src[summary_at:]
