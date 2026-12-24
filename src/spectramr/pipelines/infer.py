"""Unified Inference Pipeline - Config-Driven Single Entry Point.

``spectramr infer`` reads its inputs through :func:`run_infer_through_director`: the validation
loader over the input files, so the mask, the k-space normalization, the channel layout and the
``pre_model`` chain are the ones the arm was trained with. This module builds the model and the
strategy, supplies the strategy's per-batch forward, and writes the artifacts.

Single Source of Truth: TrainingSettings.from_yaml()
"""

import logging
import time
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from spectramr.config.schemas.adapter_bank import AdapterBankConfig
from spectramr.config.settings import TrainingSettings
from spectramr.core.compute_device import resolve_torch_device
from spectramr.core.metrics.data_range_contract import declared_data_range
from spectramr.core.module_utils import unwrap_model
from spectramr.core.seeding import run_seed
from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.data.plane.writers.service import writer_backend_provenance
from spectramr.data.precision import active_precision
from spectramr.data.readers.reader_backend import reader_backend_provenance
from spectramr.domain.exceptions import ConfigurationError, DimensionMismatchError
from spectramr.infrastructure.checkpointing.quantized_load import apply_checkpoint_quantization
from spectramr.infrastructure.checkpointing.restore import weights
from spectramr.infrastructure.inference.adapter_bank import AdapterBank
from spectramr.infrastructure.inference.adapter_switch import AdapterSwitcher
from spectramr.infrastructure.inference.inference_factory import (
    InferenceStrategyFactory,
    resolve_inference_family,
)
from spectramr.infrastructure.inference.predict_contrast import (
    expand_conditioning,
    resolve_predict_conditioning,
    resolve_predict_contrast,
)
from spectramr.infrastructure.logging.io_backend_provenance import io_backend_provenance
from spectramr.infrastructure.logging.log_policy import apply_logging_config
from spectramr.infrastructure.physics.sampling.mask_generator.poisson_backend import (
    poisson_backend_provenance,
)
from spectramr.infrastructure.reporting.inference_artifacts import (
    STATUS_COMPUTED,
    InferenceEvaluator,
    write_inference_run_summary,
)
from spectramr.infrastructure.reporting.run_hook import maybe_run_reporting
from spectramr.infrastructure.training.precision_reconciliation import apply_reconciled_precision
from spectramr.infrastructure.training.utils.domain_inference import infer_output_domain
from spectramr.infrastructure.validation.inference_settings import (
    _describe_inference_source,
    resolve_inference_settings,
)
from spectramr.pipelines.infer_director import normalization_owner, run_infer_through_director
from spectramr.pipelines.infer_gate import load_ood_gate


class KSpaceScaleSource(StrEnum):
    """Who measured a deployed route's k-space scale: the one spelling of ``kspace_scale_source``."""

    LOADER = "loader"  # the data chain's transform, on the declared scale reference

logger = logging.getLogger(__name__)


def run_inference_pipeline(
    config_path: Path | None,
    checkpoint_path: Path,
    input_path: Path | None,
    output_path: Path,
    device: str | None = "cuda",
    batch_size: int | None = None,
    from_yaml: bool = False,
    settings: TrainingSettings | None = None,
    acceleration: float | None = None,
    contrast_idx: int | None = None,
    legacy_checkpoint_timesteps: int | None = None,
    pe_gap_rule: str | None = None,
    reverse_mode: str | None = None,
    reverse_observed_input: str | None = None,
    adapter_bank: AdapterBankConfig | None = None,
) -> dict[str, Any]:
    """Unified inference pipeline using config-driven setup.

    SSOT Principle: All configuration comes from training YAML.
    Data preprocessing, model architecture, and strategy selection
    are derived from the training configuration.

    Args:
        config_path: Path to the training YAML. Optional once the checkpoint's run
            directory holds ``resolved_config.json`` (see
            :func:`resolve_inference_settings`); required with ``from_yaml``.
        checkpoint_path: Path to saved model checkpoint
        input_path: Path to input file or directory (NIfTI, NPY, HDF5)
        output_path: Path to output directory
        device: Device to run on ('auto' | 'cuda' | 'cuda:N' | 'cpu'). Inference
            is a heavy pipeline: with no accelerator and no explicit CPU opt-in
            this RAISES ``AcceleratorRequiredError`` rather than degrading to
            CPU (see :mod:`spectramr.core.compute_device`).
        batch_size: None or 1. The director serves one volume per forward, sliced or whole
            as ``data.sampling.patch_size`` decides (:func:`~spectramr.core.volume_layout.volume_feed`).
        acceleration: Not served through the director yet; a non-None value raises. The rung is
            resolved from the whole volume (see :mod:`spectramr.infrastructure.inference.predict_rung`).
        contrast_idx: Cold diffusion with ``num_contrasts > 0``: the contrast id fed to the
            model. Else it is read from a contrast keyword in each file name; neither source
            raises. See :mod:`spectramr.infrastructure.inference.predict_contrast`.
        legacy_checkpoint_timesteps: ``--legacy-checkpoint-timesteps``: the ladder T an
            unstamped cold-diffusion checkpoint is asserted to carry; recorded in ``config_source``.
        pe_gap_rule: ``--pe-gap-rule``: the rule the ``pe_gap`` geometry plane is rebuilt
            with; recorded in ``config_source``.
        reverse_mode: ``--reverse-mode``: the reverse loop the checkpoint is sampled with;
            recorded in ``config_source``.
        reverse_observed_input: ``--reverse-observed-input``, likewise.
        adapter_bank: ``--adapter-bank``: the adapter of each volume is selected from its scan
            metadata and swapped in; a scan no adapter matches raises unless it names an override.

    Returns:
        dict with output paths, metrics, and processing summary

    Raises:
        FileNotFoundError: If config or checkpoint not found
        ValueError: If config is invalid or incomplete
        AcceleratorRequiredError: If no accelerator is available and CPU was not
            explicitly requested.
    """
    # The bare ``torch.device(device)`` this replaces neither honoured "auto"
    # (torch.device("auto") is a TypeError) nor validated CUDA availability —
    # it happily built a cuda device object on a GPU-less host and only failed
    # later, deep in a ``.to(device)``. Route through the SSOT contract.
    decision = resolve_torch_device(device, pipeline="infer", source="caller")
    device_obj = torch.device(decision.device)
    logger.info(
        "Starting unified inference on %s (accelerated=%s)",
        decision.device,
        decision.accelerated,
    )

    # =====================================================================
    # PHASE 1: Load Configuration (SSOT - Single Source of Truth)
    # =====================================================================
    if settings is None:
        config, config_source = resolve_inference_settings(
            config_path,
            checkpoint_path,
            from_yaml=from_yaml,
            legacy_checkpoint_timesteps=legacy_checkpoint_timesteps,
            pe_gap_rule=pe_gap_rule,
            reverse_mode=reverse_mode,
            reverse_observed_input=reverse_observed_input,
        )
        apply_logging_config(config.logging)
    else:
        # The preamble (``main.begin_inference_run``) resolved them once already;
        # describing the source again costs a file-existence check, not a load.
        config = settings
        config_source = _describe_inference_source(
            config_path,
            checkpoint_path,
            from_yaml,
            legacy_checkpoint_timesteps,
            pe_gap_rule,
            reverse_mode,
            reverse_observed_input,
        )
    logger.info(
        "[config] inference settings from %s (%s)", config_source["path"], config_source["kind"]
    )
    from spectramr.models.init_registry import populate_model_registry

    # Config loading validates names only; the strategy and domain gates below read the registry.
    populate_model_registry()
    _refuse_residual_at_predict(config)

    # Workflow maturity gate — a STUB regime cannot run inference either.
    # EVAL_ONLY regimes are allowed to predict (only training is blocked).
    from spectramr.domain.workflows import enforce_pipeline_maturity_for_config

    enforce_pipeline_maturity_for_config(config, "predict")
    _refuse_reference_conditioned(config)

    paradigm = _resolve_inference_paradigm(config)
    multi_stage = _is_multi_stage(config)
    logger.info(f"Config loaded: model={config.model.model_type}, paradigm={paradigm}")
    if not multi_stage:
        _refuse_unservable_strategy(config)

    # =====================================================================
    # PHASE 2: Create Model/Strategy and Load Checkpoint
    # =====================================================================
    gate = None
    if multi_stage:
        if config.certification.ood_gate is not None:
            raise ConfigurationError("certification.ood_gate is not supported on a multi-stage arm.")
        logger.info("Using MultiTrainingStrategy for multi-stage inference")
        from spectramr.infrastructure.inference.multi_inference_strategy import (
            MultiInferenceStrategy,
        )
        from spectramr.infrastructure.training.strategies.pipeline_strategy import (
            MultiTrainingStrategy,
        )

        if adapter_bank is not None:
            raise ConfigurationError("--adapter-bank is not served for a multi-stage checkpoint")
        multi_strategy = MultiTrainingStrategy(env=config, device=device_obj)
        multi_strategy.load_checkpoint(str(checkpoint_path))
        multi_strategy.eval_mode()

        # We dummy-out the model variable for later phases
        model = torch.nn.Identity()
        if hasattr(multi_strategy, "multi_stages") and multi_strategy.multi_stages:
            # Provide an internal module for shape/channel extraction
            model = next(iter(multi_strategy.multi_stages.values()))

        strategy = MultiInferenceStrategy(multi_strategy, device_obj, config.model_dump())
        logger.info(f"Using inference strategy: {strategy.__class__.__name__}")
    else:
        logger.info(f"Creating model: {config.model.model_type}")
        # Build through the SAME canonical builder training uses (the `fit.py`
        # precedent for a pipeline importing ModelBuilder).
        #
        # `ModelFactory.create_model(config.model)` -- what this replaces -- was
        # handed a bare ModelConfigSchema and so took the branch injecting only
        # in/out_channels plus the two diffusion blocks. It never injected
        # `acceleration_config`, dropped on all 58 kspace_filling arms, every
        # one of which declares `undersampling:`; and never injected
        # `kspace_log_scaled`, whose absence makes the 12 arms setting
        # `output_kspace_clip_ratio` raise at construction (#1306).
        #
        # ModelBuilder's injections are contract-gated against the generator's
        # own __init__ signature, so this cannot hand a model a kwarg it does
        # not accept, and its SSOT reconciliations raise on a config that
        # disagrees with itself. GeneratorBuilder places the module on
        # `device_obj` as it builds, so no `.to()` is needed here.
        from spectramr.infrastructure.training.builders.model_builder import ModelBuilder

        model = ModelBuilder(config, device_obj).build_generator().validate().build()["generator"]
        logger.info("Model created on %s via ModelBuilder", device_obj)

        logger.info(f"Loading checkpoint: {checkpoint_path}")
        weights(checkpoint_path, _scored_part(config), model, policy="exact")
        if apply_checkpoint_quantization(model, checkpoint_path):
            logger.info("Fake-quantization of the compress_ptq checkpoint attached")
        logger.info("Checkpoint loaded successfully")

        # Strict train<->infer transform parity: the signature the run stamped at save time.
        from spectramr.data.chain.signature import enforce_train_infer_parity
        from spectramr.infrastructure.checkpointing.restore import read_transform_signature

        _infer_sig = enforce_train_infer_parity(
            config, read_transform_signature(checkpoint_path)
        )
        logger.info(
            "[STRICT-PARITY] Transform signature %s… — inference proceeds.",
            _infer_sig[:16],
        )
        gate = load_ood_gate(config, Path(checkpoint_path), model, _infer_sig)

        # =====================================================================
        # PHASE 3: Create Inference Strategy (Training Paradigm)
        # =====================================================================
        logger.info(f"Creating inference strategy for paradigm: {paradigm}")
        strategy = InferenceStrategyFactory.create(
            model,
            device_obj,
            config.model_dump(),
            strategy_type=paradigm,
            output_domain=infer_output_domain(config),
        )
        # Before the director builds the loaders: it declares the compute dtype data.precision reads.
        apply_reconciled_precision(config)
        logger.info(f"Using inference strategy: {strategy.__class__.__name__}")

    # =====================================================================
    # PHASE 4: Route every input through the director
    # =====================================================================
    if input_path is None:
        raise ValueError(
            "input_path is required. To score the arm's held-out test set use "
            "`infer --test-split` (the campaign test pass)."
        )
    if batch_size not in (None, 1):
        raise ConfigurationError(
            f"batch_size={batch_size}: infer serves one volume per forward through the director; "
            "leave batch_size unset."
        )
    input_files = _collect_input_files(Path(input_path))
    logger.info(f"Found {len(input_files)} input file(s)")
    if not input_files:
        raise ValueError(f"No input files found in {input_path}")

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_path}")

    owner = bool(getattr(strategy, "owns_kspace_normalization", False))
    _refuse_unserved_at_predict(config, strategy, acceleration)
    finalize, kspace_written = _written_domain(config)
    evaluator = InferenceEvaluator(
        _declared_metrics(config), device=str(device_obj), data_range=declared_data_range(config, config.metrics)
    )
    switcher = _adapter_switcher(adapter_bank, model)
    predict = _batch_predictor(
        config,
        model,
        strategy,
        device_obj,
        multi_stage=multi_stage,
        contrast_idx=contrast_idx,
        switcher=switcher,
    )
    started_at = time.monotonic()

    model.eval()
    routed = run_infer_through_director(
        config,
        input_files,
        predict=predict,
        output_dir=output_path,
        device=device_obj,
        owns_normalization=owner,
        finalize=finalize,
        evaluator=evaluator,
        gate=gate,
    )

    # =====================================================================
    # PHASE 5: Report Artifacts
    # =====================================================================
    # ORDERING IS LOAD-BEARING: the artifacts must be on disk BEFORE the reporting hook draws,
    # or the figures that read them soft-skip.
    results = {
        "config_used": config_source["path"],
        "config_source": config_source,
        "checkpoint_used": str(checkpoint_path),
        "paradigm": paradigm,
        "model_type": config.model.model_type,
        "pipeline_version": INFER_PIPELINE_VERSION,
        "outputs": routed["outputs"],
        "output_intensity": {
            "writer": "director",
            "format": routed["output_format"],
            "kspace_to_magnitude": kspace_written,
            "kspace_denormalized": routed["kspace_denormalized"],
            "normalization_owner": routed["normalization_owner"],
            "loader_mask": routed["loader_mask"],
        },
        "input_routing": {
            key: routed[key]
            for key in (
                "input_sampling",
                "loader_mask",
                "normalization_owner",
                "pre_model",
                "num_slices",
                "volume_feed",
                "chunk_size",
                "index_path",
                "data_plane",
            )
        },
        "num_processed": routed["num_volumes"],
        "failures": [],
        "data_consistency_at_predict": strategy.predict_dc_provenance(),
        "draws_at_predict": strategy.draw_provenance(),
        "kspace_at_predict": _kspace_provenance(config, owner),
        "rung_at_predict": {"acceleration_requested": acceleration, "files": []},
        "ood_gate_at_predict": routed["ood_gate"],
    }
    if switcher is not None:
        results["adapter_selection"] = switcher.summary()
    artifacts = evaluator.write(output_path)
    write_inference_run_summary(
        output_path,
        model=model,
        duration_sec=time.monotonic() - started_at,
        effective_batch=1,
        extra={
            "pipeline": "infer",
            "pipeline_version": INFER_PIPELINE_VERSION,
            "config_used": config_source["path"],
            "config_source": config_source,
            "checkpoint_used": str(checkpoint_path),
            "paradigm": paradigm,
            "model_type": config.model.model_type,
            "num_processed": results["num_processed"],
            "num_failed": 0,
            "seed": run_seed(),
            "writer_backend": writer_backend_provenance(),
            "poisson_mask_backend": poisson_backend_provenance(),
            "reader_backend": reader_backend_provenance(),
            "data_precision": active_precision().provenance(),
            "io_backend": io_backend_provenance(str(device_obj)),
            "data_consistency_at_predict": results["data_consistency_at_predict"],
            "draws_at_predict": results["draws_at_predict"],
            "kspace_at_predict": results["kspace_at_predict"],
            "rung_at_predict": results["rung_at_predict"],
            "ood_gate_at_predict": results["ood_gate_at_predict"],
            "input_routing": results["input_routing"],
            "output_intensity": results["output_intensity"],
            **({"adapter_selection": results["adapter_selection"]} if switcher else {}),
        },
    )
    outcomes = evaluator.outcomes()
    results["metrics"] = {o.name: o.values for o in outcomes if o.status == STATUS_COMPUTED}
    results["metrics_skipped"] = {o.name: o.reason for o in outcomes if o.status != STATUS_COMPUTED}
    results["artifacts"] = {k: str(v) for k, v in artifacts.items()}

    maybe_run_reporting(config, run_dir=output_path, logger_=logger)

    logger.info(
        f"Inference complete. Processed {results['num_processed']} file(s). "
        f"Outputs saved to {output_path}"
    )
    return results


#: Stamped in every ``results`` and ``run_summary.json``. Version 2 is the director route: its
#: outputs are not comparable with the standalone reader's (de-normalized, loader-mask-matched).
INFER_PIPELINE_VERSION = 2


def _refuse_residual_at_predict(config: Any) -> None:
    """Stage A residual members are a validation deliverable; predict support is deferred."""
    from spectramr.config.schemas.residual_sampling import residual_mode

    validation = getattr(config, "validation", None)
    mode = residual_mode(getattr(validation, "sampling", None))
    if mode != "none":
        raise ConfigurationError(
            f"validation.sampling.residual.mode={mode!r} is served by validation only "
            "(spectramr infer --test-split); predict writes the single-call mean. Set the mode "
            "to none for predict."
        )


def _refuse_unserved_at_predict(config: Any, strategy: Any, acceleration: float | None) -> None:
    """Raise for a per-file feature the director route does not serve, before any file is read."""
    from spectramr.infrastructure.training.strategies.mixins.recorrupted_inference import (
        resolve_recorrupted_inference,
    )

    if config.validation is not None and config.validation.export_kspace:
        raise ConfigurationError(
            "validation.export_kspace is read by the held-out test pass only; plain infer writes "
            "no k-space. Run `spectramr infer --test-split -O validation.export_kspace=true`."
        )
    if acceleration is not None:
        raise ConfigurationError(
            f"--acceleration={acceleration:g} is not served through the director: the rung is "
            "built from the whole volume. Run the cold-diffusion ladder through validation."
        )
    if getattr(strategy, "predict_dc", None) is not None:
        raise ConfigurationError(
            "physics.data_consistency.apply_at_predict is not served through the director: its "
            "mask and measurement are per volume. Disable it for infer, or run validation."
        )
    if resolve_recorrupted_inference(config) is not None:
        raise ConfigurationError(
            "validation.scoring.recorrupted_inference is not served through the director: its "
            "estimator reads the validation batch's maps and noise covariance. Run validation."
        )
    # The inference strategy's capability to unwhiten, not the arm's model type (settings).
    if config.data.coils.whitening.enabled and not getattr(strategy, "unwhitens_coils", False):
        raise ConfigurationError(
            "data.coils.whitening.enabled: the val chain whitens the input, and "
            f"{type(strategy).__name__} cannot map its output back to raw coils."
        )


def _batch_predictor(
    config: Any,
    model: torch.nn.Module,
    strategy: Any,
    device_obj: torch.device,
    *,
    multi_stage: bool,
    contrast_idx: int | None,
    switcher: AdapterSwitcher | None = None,
) -> Callable[[torch.Tensor, Mapping[str, Any]], torch.Tensor]:
    """The per-batch forward the director calls: the strategy's own ``infer_single`` and kwargs.

    The strategy keeps its sampling loop. The kwargs are what the old per-file path supplied:
    the loader's scale for a strategy that inverts it on its own output, the acquired lines of a cold-diffusion
    forward, and the contrast or conditioning the file name or the loader names.
    """
    owner = bool(getattr(strategy, "owns_kspace_normalization", False))
    run_kwargs = strategy.settings_kwargs(config)
    in_channels = getattr(unwrap_model(model), "in_channels", None)
    expected_channels = strategy.loader_input_channels(in_channels)
    file_values: dict[str, Any] = {}

    def per_file(key: str, source: Path, compute: Callable[[], Any]) -> Any:
        # Every chunk of one volume shares the file's mask, contrast and conditioning.
        if file_values.get("source") != source:
            file_values.clear()
            file_values["source"] = source
        if key not in file_values:
            file_values[key] = compute()
        return file_values[key]

    def predict(model_input: torch.Tensor, batch: Mapping[str, Any]) -> torch.Tensor:
        source = Path(_single(batch["source_path"]))
        if switcher is not None:
            switcher.activate(str(source), batch)
        if expected_channels is not None and model_input.shape[1] != expected_channels:
            raise DimensionMismatchError(
                f"{source.name}: the input has {model_input.shape[1]} channel(s) after the "
                f"loader and pre_model, but the model built from this config accepts "
                f"{expected_channels}. Inference will not reshape the acquisition to fit; "
                "fix the checkpoint, the config or the pre_model chain."
            )
        kwargs: dict[str, Any] = {**run_kwargs, **strategy.sample_kwargs(batch)}
        if owner and "kspace_scale" in batch:
            kwargs["kspace_scale"] = batch["kspace_scale"].to(device_obj).reshape(-1)
        if "coil_unwhitener" in batch:
            kwargs["coil_unwhitener"] = batch["coil_unwhitener"].to(device_obj)
        if owner and getattr(strategy, "acquisition_line_dim", None) is not None:
            kwargs["measured_lines"] = _predict_acquired_lines(strategy, source, model_input)
        if getattr(strategy, "rung_process", None) is not None and per_file(
            "has_mask", source, lambda: _file_has_mask(source)
        ):
            raise ConfigurationError(
                f"{source.name} carries a mask dataset, which selects a cold-diffusion rung. Rung "
                "predict is not served through the director."
            )
        rows = model_input.shape[0]
        conditioning = per_file(
            "conditioning",
            source,
            lambda: _predict_conditioning(config, model, strategy, source, contrast_idx),
        )
        if conditioning is not None:
            kwargs.update(expand_conditioning(conditioning, rows))
        else:
            contrast = per_file(
                "contrast", source, lambda: _predict_contrast(config, source, contrast_idx)
            )
            if contrast is not None:
                kwargs["contrast_idx"] = contrast.expand(rows)
        with torch.no_grad():
            if multi_stage:
                if kwargs:
                    raise ConfigurationError(
                        "A multi-stage checkpoint takes no per-file kwargs, but this arm needs "
                        f"{sorted(kwargs)}."
                    )
                return _first(strategy.infer_single(model_input))
            return _first(strategy.infer_single(model_input, **kwargs))

    return predict


def _adapter_switcher(
    config: AdapterBankConfig | None, model: torch.nn.Module
) -> AdapterSwitcher | None:
    """The bank's switcher for ``model``, or ``None`` when no bank is declared."""
    if config is None:
        return None
    return AdapterSwitcher(AdapterBank.build(config), model)


def _single(value: Any) -> Any:
    """The one item of a batch-of-one field."""
    if isinstance(value, (list, tuple)):
        return value[0]
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)[0].item()
    return value


def _file_has_mask(path: Path) -> bool:
    from spectramr.data.io_strategies import load_h5_dataset_if_present

    return load_h5_dataset_if_present(path, "mask") is not None


def _written_domain(config: Any) -> tuple[Callable[[torch.Tensor], torch.Tensor] | None, bool]:
    """The k-space-to-image step for a k-space output, and whether it applies.

    The resolved output domain decides it, never the channel parity. An odd channel count cannot
    be real/imag k-space, so a guessed domain is overruled and a declared one raises.
    """
    from spectramr.infrastructure.training.utils.domain_inference import resolve_output_domain

    decision = resolve_output_domain(config)
    if decision.domain != "kspace":
        return None, False

    def to_image(output: torch.Tensor) -> torch.Tensor:
        if output.is_complex() or output.ndim != 4:
            return output
        if output.shape[1] % 2 != 0:
            if decision.declared:
                raise ValueError(
                    f"Declared k-space output has {output.shape[1]} channels; real/imag "
                    "interleaved k-space needs an even count."
                )
            logger.warning(
                "Output domain was guessed as k-space by cascade tier %d, but the output has %d "
                "channels; saving it as an image. Declare model.target_domain on this arm.",
                decision.tier,
                output.shape[1],
            )
            return output
        from spectramr.infrastructure.physics.fft_ops import ifft2c

        B, C, H, W = output.shape
        complex_output = torch.view_as_complex(
            output.permute(0, 2, 3, 1).contiguous().view(B, H, W, C // 2, 2)
        ).permute(0, 3, 1, 2)
        return torch.sqrt(torch.sum(ifft2c(complex_output).abs() ** 2, dim=1, keepdim=True))

    return to_image, True


def _kspace_provenance(config: Any, owner: bool) -> dict[str, Any]:
    """What the route did to k-space, stamped beside the run's other provenance."""
    spec = NormalizationPlan.from_config(config).kspace
    return {
        "kspace_normalised": spec.enabled,
        "kspace_normalisation_owner": normalization_owner(spec.enabled, owner),
        "kspace_scale_source": KSpaceScaleSource.LOADER.value if spec.enabled else None,
        "kspace_scale_reference": spec.scale_reference if spec.enabled else None,
        "kspace_scale_granularity": (
            "slice" if getattr(config.data, "slice_level_records", False) else "volume"
        ),
        "kspace_normalization": None
        if not spec.enabled
        else {
            "percentile": spec.percentile,
            "log_scaling": spec.log_scaling,
            "scale_domain": spec.scale_domain,
        },
        "recorrupted_inference": None,
        "estimator_inputs": {},
        "coil_whitening": config.data.coils.whitening.model_dump(),
        # The val chain's coil_subset zeroes the other coils before the whitening.
        "coil_eval_keep": config.data.coils.eval_keep,
        "coil_eval_keep_reference": (
            None if config.data.coils.eval_keep is None else config.data.coils.eval_keep_reference
        ),
    }


def _resolve_inference_paradigm(config: Any) -> str:
    """The inference family the arm's training strategy class declares."""
    return resolve_inference_family(config)


def _is_multi_stage(config: Any) -> bool:
    """Whether the arm trains through ``MultiTrainingStrategy``, whose checkpoint holds every stage."""
    from spectramr.infrastructure.training.strategies.pipeline_strategy import (
        MultiTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    return issubclass(TrainingStrategyFactory().get_strategy_class(config), MultiTrainingStrategy)


def _refuse_unservable_strategy(config: Any) -> None:
    """Raise when the arm's training strategy builds its network input where ``infer`` cannot."""
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    try:
        strategy_cls = TrainingStrategyFactory().get_strategy_class(config)
    except ConfigurationError:
        return
    blocker = getattr(strategy_cls, "standalone_infer_blocker", None)
    reason = blocker(config) if blocker is not None else None
    if reason:
        raise ConfigurationError(f"infer cannot serve {strategy_cls.__name__}: {reason}.")


def _declared_metrics(config: TrainingSettings) -> list[str]:
    """The metric names this arm declares, resolved the way TRAINING resolves them.

    Deliberately not a second resolver. ``metrics.compute`` wins outright when
    present and the legacy ``compute_*`` flags are the fallback, with the same
    strict/lenient split (an explicit name raises, a dangling flag warns) -- and
    the only way to be sure of that is to call the code training calls. A private
    method is an awkward thing for a pipeline to reach for, but the alternative is
    a fourth implementation of a selection rule that already exists in three
    places, and a report whose metric set silently disagrees with the run it
    describes is exactly the divergence this change set exists to close.
    ``pipelines/training_loop.py`` reaches the same class the same way.
    """
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
        MetricsMixin,
    )

    # The method keeps only its warn-once flag on ``self``; a bare holder carries it
    # without constructing a strategy mixin outside a strategy.
    return MetricsMixin._extract_metrics_from_config(SimpleNamespace(), config.metrics)


def _scored_part(config: TrainingSettings) -> str:
    """The checkpoint part validation graded: the EMA shadow when the arm trains one.

    A file from an EMA arm without a shadow makes ``weights`` raise, which is the
    intended refusal: the live generator there is not the model that was selected.
    """
    ema = getattr(config, "ema", None)
    return "ema" if ema is not None and ema.enabled else "generator"


def _collect_input_files(input_path: Path) -> list[Path]:
    """Collect all valid input files."""
    input_files = []

    if input_path.is_file():
        if input_path.suffix == ".txt":
            # File manifest
            logger.info(f"Reading file manifest from {input_path}")
            with open(input_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    p = Path(line)
                    if not p.is_absolute():
                        p = input_path.parent / line
                    if p.exists():
                        input_files.append(p)
                    else:
                        logger.warning(f"File not found: {line}")
        else:
            # Single file
            input_files = [input_path]
    else:
        # Directory - collect all data files
        for suffix in ["*.nii.gz", "*.nii", "*.npy", "*.h5", "*.hdf5"]:
            input_files.extend(input_path.glob(suffix))

    return sorted(set(input_files))  # Remove duplicates


def _refuse_reference_conditioned(config: Any) -> None:
    """Refuse a source-contrast-conditioned arm before any model is built.

    Such a generator was built with ``model_kwargs.reference_channels > 0`` and
    raises inside ``prepend_reference`` without a reference; predict reads one
    input file and has no source-contrast input to supply it.
    """
    kwargs = getattr(config.model, "model_kwargs", None) or {}
    channels = int(kwargs.get("reference_channels") or 0)
    if channels > 0:
        raise ConfigurationError(
            f"model.model_kwargs.reference_channels={channels}: this arm is conditioned on a "
            "source-contrast reference (data.pairing.source_layout: separate), and predict has "
            "no source-contrast input to supply it. Evaluate it through validation "
            "(`spectramr train --validate-only`), whose loader serves batch['kspace_source']."
        )


def _predict_conditioning(
    config: TrainingSettings,
    model: torch.nn.Module,
    strategy: Any,
    input_file: Path,
    explicit: int | None,
) -> dict[str, Any] | None:
    """``contrast_idx`` / ``acquisition_params`` for a generator training fed them (#2410).

    ``None`` for cold diffusion (``_predict_contrast`` owns it) and for any arm trained
    unconditioned. A strategy that would drop the kwargs before the forward is refused.
    """
    if "kspace_cold_diffusion" in str(config.model.model_type).lower():
        return None
    conditioning = resolve_predict_conditioning(
        config.data.multi_contrast, model.forward, input_file, explicit
    )
    if conditioning is not None and not getattr(strategy, "forwards_contrast_conditioning", False):
        raise ConfigurationError(
            f"{type(strategy).__name__} does not pass contrast_idx/acquisition_params to the "
            f"forward, but {config.model.model_type} was trained conditioned on them; predicting "
            "through it would serve unconditioned output."
        )
    return conditioning


def _predict_contrast(
    config: TrainingSettings, input_file: Path, explicit: int | None
) -> torch.Tensor | None:
    """The contrast id for this file, for a cold-diffusion arm trained with ``num_contrasts > 0``."""
    kwargs = config.model.model_kwargs or {}
    if "kspace_cold_diffusion" not in str(config.model.model_type).lower():
        if explicit is not None:
            raise ConfigurationError(
                "--contrast-idx applies to kspace_cold_diffusion checkpoints and to generators "
                "trained with data.multi_contrast.enabled."
            )
        return None
    if str(getattr(config.data.dataset_type, "value", config.data.dataset_type)).lower() == "m4raw":
        from spectramr.data.m4raw.constants import CONTRAST_MAP

        contrast_map: dict[str, int] = CONTRAST_MAP
    else:
        contrast_map = config.data.multi_contrast.contrast_map
    return resolve_predict_contrast(
        int(kwargs.get("num_contrasts", 0) or 0), input_file, explicit, contrast_map
    )


def _first(output: Any) -> torch.Tensor:
    """The prediction out of a strategy's ``(output, extras)`` tuple, or the output itself."""
    return output[0] if isinstance(output, tuple) else output


def _predict_acquired_lines(
    strategy: Any, input_file: Path, tensor: torch.Tensor
) -> torch.Tensor | None:
    """``[B, N]`` bool acquired phase-encode lines for a strategy that counts R over them (#2572).

    ``None`` when the strategy has no line axis (``acquisition_line_dim`` absent or
    ``None``), so every other arm's call is unchanged. Otherwise the support comes
    from the file's ISMRMRD encoding limits (M4Raw's count-in-``maximum`` header resolves
    through the file's own data lines, see ``acquired_lines_for_input``) and an
    unavailable or inconsistent header RAISES: the
    input's own zero lines cannot tell never-acquired padding from lines the
    undersampling dropped, and the full plane is the shift this closes.
    """
    dim = getattr(strategy, "acquisition_line_dim", None)
    if dim is None:
        return None
    from spectramr.core.acquired_lines import acquired_lines
    from spectramr.data.ismrmrd_limits import acquired_lines_for_input

    return acquired_lines_for_input(input_file, acquired_lines(tensor, dim))
