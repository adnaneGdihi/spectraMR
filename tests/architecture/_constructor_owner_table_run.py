"""Run-scoped rules for the constructor-owner gate (``test_constructor_owners.py``).

A component here is stateful or expensive and built once per run: the environment
director and the builders it drives, the loss computer, the metric computers, the
k-space forward process and mask accelerators, and the per-dataset stores. Building
one twice in a run loads a second VGG, a second weight table or a second store and
splits the state the run reports. An extra site is legitimate only when it builds a
different object on purpose (another entry point, a pipeline stage, a prior model, a
validation twin), and its reason says which. Everything else is debt in
``baselines/constructor_owners.json``, shrink only.

Excluded on purpose: ``construct_generator``
(composite models build their inner backbones), ``create_loss`` and ``get_metric``
(registry consumers, one object per declared term), ``build_dc_layer`` (unrolled
models build one per cascade), ``DataLoader`` (owned by
``scripts/ci/check_dataloader_construction_ssot.py``).
"""

from __future__ import annotations

from ._constructor_owners import Rule

_S = "spectramr."
_P = "src/spectramr/"
_OWNER = "owner"
_TB = _S + "infrastructure.training.builders."
_DIRECTOR = (
    _P + "infrastructure/training/builders/director.py",
    "TrainingEnvironmentDirector.build_environment",
)
_STAGE = "one per declared pipeline stage, each its own model and objective"
_INFER = "`infer`: an inference process, no training environment is built in it"
_EXPORT = "`export`: an export process, no training environment is built in it"
_OPERATION = "`checkpoint-op run`: an operation process over finished checkpoints, no training environment is built in it"
_FIT = "scripting API (`spectramr.fit`): its own run, the director is never built in it"
_MAKE = "scripting API (`spectramr.make`): builds one component for the caller, no run"
_PROBE = "`audit --probe`: the pre-flight forward probe, a separate process from training"
_STRATEGY = "this paradigm's one loss computer; strategies are exclusive within a run"
_LAZY = "built lazily on first use and cached on self, so at most once per run"


def _strategy(module: str, qual: str, why: str = _STRATEGY) -> tuple[str, str, str]:
    return (_P + "infrastructure/training/strategies/" + module, qual, why)


RUN_RULES: tuple[Rule, ...] = (
    Rule(
        key="training_environment_director",
        target=(_TB + "director", "TrainingEnvironmentDirector"),
        owners=((_P + "pipelines/training/pipeline/environment.py", "build_environment", _OWNER),),
    ),
    Rule(
        key="model_builder",
        target=(_TB + "model_builder", "ModelBuilder"),
        owners=(
            (*_DIRECTOR, _OWNER),
            (_P + "pipelines/infer_model.py", "build_network", _INFER),
            (_P + "cli/commands/export.py", "export", _EXPORT),
            (
                _P + "infrastructure/services/downstream/segmentation_scorer.py",
                "load_segmenter",
                "the frozen downstream segmenter: a second, different network on purpose",
            ),
            (_P + "infrastructure/checkpoint_ops/runner_io.py", "build_model_and_loaders", _OPERATION),
            (
                _P + "infrastructure/orchestration/campaign_evaluator.py",
                "CampaignEvaluator._reconstruct_model_from_config",
                "campaign evaluation: one model per finished run being scored",
            ),
            (_P + "pipelines/fit.py", "_build_discriminator_from_config", _FIT),
            (_P + "pipelines/make.py", "make_model", _MAKE),
        ),
    ),
    Rule(
        key="generator_builder",
        target=(_S + "infrastructure.builders.leaf.model_builders", "GeneratorBuilder"),
        owners=(
            (
                _P + "infrastructure/training/builders/model_builder.py",
                "ModelBuilder.build_generator",
                _OWNER,
            ),
            _strategy(
                "diffusion/setup.py",
                "_setup_prior_model",
                "the conditioning prior: a different, frozen model loaded from its own checkpoint",
            ),
            _strategy("pipeline_strategy.py", "MultiTrainingStrategy._create_stage_model", _STAGE),
        ),
    ),
    Rule(
        key="loss_builder",
        target=(_TB + "loss_builder", "LossBuilder"),
        owners=(
            (*_DIRECTOR, _OWNER),
            _strategy("pipeline_strategy.py", "MultiTrainingStrategy._build_stage_losses", _STAGE),
            (_P + "pipelines/fit.py", "fit", _FIT),
            (_P + "pipelines/fit.py", "Trainer.evaluate", _FIT + " (evaluate-only)"),
            (
                _P + "infrastructure/domain_validation.py",
                "validate_loss_domains",
                "reads the enabled-loss list from the config; builds no loss module",
            ),
        ),
    ),
    Rule(
        key="data_builder",
        target=(_TB + "data_builder", "DataBuilder"),
        owners=(
            (*_DIRECTOR, _OWNER),
            (
                _P + "pipelines/ablation.py",
                "run_ablation_pipeline",
                "the data-fraction subsets the ablation compares, not the run's loaders",
            ),
        ),
    ),
    Rule(
        key="optimization_builder",
        target=(_TB + "optimization_builder", "OptimizationBuilder"),
        owners=((*_DIRECTOR, _OWNER),),
    ),
    Rule(
        key="loss_computer",
        target=(_S + "models.losses.computers.base", "BaseLossComputer"),
        owners=(
            _strategy("reconstruction.py", "ReconstructionStepMixin.__init__"),
            _strategy("diff_siren.py", "DIFFSirenStrategy.__init__"),
            _strategy("diffusion/initialise.py", "initialise"),
            _strategy(
                "diffusion/critic.py",
                "_adversarial_loss_computer",
                "the discriminator step's GAN computer, a different objective; " + _LAZY,
            ),
            _strategy("diffusion/x_diffusion.py", "XDiffusionTrainingStrategy.__init__"),
            _strategy(
                "disentangled_diffusion_strategy.py",
                "DisentangledDiffusionStrategy._setup_strategy_specific_components",
            ),
            _strategy(
                "disentangled_strategy.py",
                "DisentangledTrainingStrategy._setup_strategy_specific_components",
                _STRATEGY + ", plus the critic's GAN computer (a different objective)",
            ),
            _strategy(
                "disentangled_vae_strategy.py",
                "DisentangledVAETrainingStrategy._setup_strategy_specific_components",
            ),
            _strategy("domain_adaptation.py", "DomainAdaptationTrainingStrategy.__init__"),
            _strategy(
                "graph_cold_diffusion_strategy.py",
                "GraphColdDiffusionStrategy._step_computer",
                _LAZY,
            ),
            _strategy(
                "guided_sr_strategy.py",
                "GuidedSuperResolutionStrategy._setup_strategy_specific_components",
            ),
            _strategy("hssc_strategy.py", "HSSCStrategy.__init__"),
            _strategy("ib_active_acquisition_strategy.py", "IBActiveAcquisitionStrategy.__init__"),
            _strategy(
                "masked_strategy.py", "MaskedPretrainingStrategy._step_computer", _LAZY
            ),
            _strategy(
                "mixins/adversarial.py",
                "AdversarialMixin.setup_adversarial",
                "the adversarial mixin's GAN computer, for strategies that add a critic",
            ),
            _strategy("pretraining.py", "MAEPretrainingStrategy.__init__"),
            _strategy("slice_to_volume_strategy.py", "SliceToVolumeStrategy.__init__"),
            _strategy("vae.py", "VAETrainingStrategy.__init__"),
            _strategy("vae.py", "VQVAETrainingStrategy.__init__"),
            _strategy(
                "vf_admm_strategy.py", "ConcreteVFADMMStrategy._setup_strategy_specific_components"
            ),
            _strategy("volumetric.py", "TRELLISTrainingStrategy.__init__"),
            (_P + "infrastructure/validation/forward_probe.py", "_configured_loss_total", _PROBE),
        ),
    ),
    Rule(
        key="validation_metrics_factory",
        target=(_S + "core.metrics.computer", "create_validation_metrics_computer"),
        owners=(
            (
                _P + "infrastructure/training/strategies/mixins/metrics_mixin.py",
                "MetricsMixin._get_validation_metrics_computer",
                _OWNER,
            ),
            (
                _P + "infrastructure/training/strategies/mixins/metrics_mixin.py",
                "MetricsMixin._get_training_metrics_computer",
                "the train-time metric set: a different metric list, cached on the strategy",
            ),
            (
                _P + "pipelines/eval_baselines.py",
                "run_baseline_evaluation",
                "`eval-baselines`: its own process; voxel and segmentation sets, built once",
            ),
        ),
    ),
    Rule(
        key="validation_metrics_computer",
        target=(_S + "core.metrics.computer", "ValidationMetricsComputer"),
        owners=((_P + "core/metrics/computer.py", "create_validation_metrics_computer", _OWNER),),
    ),
    Rule(
        # Built only by name, in ``build_forward_process`` (``cls(**kwargs)``), which the
        # scanner cannot attribute; its callers are the ``forward_process`` rule.
        key="kspace_undersampling_process",
        target=(_S + "models.diffusion.kspace_process.process", "KSpaceUndersamplingProcess"),
        route="models/diffusion/forward_process_registry.py::build_forward_process",
    ),
    Rule(
        key="forward_process",
        target=(_S + "models.diffusion.forward_process_registry", "build_forward_process"),
        owners=(
            (
                _P + "models/child_registries.py",
                "_ForwardProcessRegistry.build",
                _OWNER + " (the backbone's process child; init_stages.process.build_process routes here)",
            ),
            (
                _P + "infrastructure/validation/witness/checks/schedule_certification_common.py",
                "build_process_from_config",
                "the audit twin: a second process on purpose, rebuilt from the config for the "
                "schedule witnesses and health checks, also inside the training process "
                "(validate_config_health, bootstrap witnesses); memoised, released after bootstrap",
            ),
        ),
    ),
    Rule(
        key="kspace_accelerator",
        target=(_S + "infrastructure.physics.sampling.factory", "create_kspace_accelerator"),
        owners=(
            (
                _P + "infrastructure/training/utils/kspace_masks.py",
                "KSpaceMaskGenerator._get_accelerator",
                _OWNER + " (caches one accelerator per resolved pattern)",
            ),
        ),
    ),
    Rule(
        key="noise_covariance_store",
        target=(_S + "data.m4raw.noise_covariance_store", "NoiseCovarianceStore"),
        calls=("", "declared"),
        owners=(
            (_P + "data/m4raw/options.py", "M4RawOptions._configure_core", _OWNER),
        ),
    ),
    Rule(
        key="nex_shift_store",
        target=(_S + "data.m4raw.nex_shift_store", "NexShiftStore"),
        calls=("", "declared"),
        owners=(
            (_P + "data/m4raw/options_nex.py", "M4RawNexOptions._configure_nex", _OWNER),
        ),
    ),
    Rule(
        key="coil_map_source",
        target=(_S + "data.m4raw.coil_map_source", "CoilMapSource"),
        calls=("", "declared"),
        owners=(
            (
                _P + "data/m4raw/refusals.py",
                "M4RawRefusals._coil_map_source",
                _OWNER,
            ),
            (
                _P + "data/builders/dataset_instantiator.py",
                "DatasetInstantiator._kept_measurement_maps",
                "the k-space route's validation maps (data.coils.keep_measurement); dataset "
                "routes are exclusive within a run, so the m4raw owner builds none beside it",
            ),
        ),
    ),
)
