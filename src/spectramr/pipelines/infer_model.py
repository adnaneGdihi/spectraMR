"""The model of an arm, built and loaded once: the part of ``infer`` that no input file changes."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from spectramr.config.settings import TrainingSettings
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.quantized_load import apply_checkpoint_quantization
from spectramr.infrastructure.checkpointing.restore import weights
from spectramr.infrastructure.inference.inference_factory import InferenceStrategyFactory
from spectramr.infrastructure.training.precision_reconciliation import apply_reconciled_precision
from spectramr.infrastructure.training.utils.domain_inference import infer_output_domain
from spectramr.pipelines.infer_gate import load_ood_gate

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedModel:
    """A checkpoint on its device with its inference strategy, and what it was opened from."""

    config: TrainingSettings
    checkpoint_path: Path
    model: torch.nn.Module
    strategy: Any
    gate: Any
    paradigm: str
    multi_stage: bool

    def check(self, config: TrainingSettings, checkpoint_path: Path | str) -> None:
        """Raises unless this model was opened from ``config`` and ``checkpoint_path``."""
        if self.config is not config or self.checkpoint_path != Path(checkpoint_path):
            raise ConfigurationError(
                f"the loaded model came from {self.checkpoint_path} and its own settings, not "
                f"from {checkpoint_path} and the settings of this call"
            )


def build_network(config: TrainingSettings, device_obj: torch.device) -> torch.nn.Module:
    """The arm's network without weights."""
    # The builder training uses: ModelFactory on the bare model config drops the acceleration
    # and k-space scaling settings a cold-diffusion arm needs (#1306).
    from spectramr.infrastructure.training.builders.model_builder import ModelBuilder

    model = ModelBuilder(config, device_obj).build_generator().validate().build()["generator"]
    logger.info("Model created on %s via ModelBuilder", device_obj)
    return model


def load_checked(
    config: TrainingSettings, checkpoint_path: Path, device_obj: torch.device, *, part: str
) -> tuple[torch.nn.Module, str]:
    """The arm's network with ``part`` of the checkpoint, quantized as it was trained, and the transform
    signature of the run, which the data of ``config`` must have. The out-of-distribution gate is for the caller."""
    model = build_network(config, device_obj)
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    from spectramr.data.chain.signature import enforce_train_infer_parity
    from spectramr.infrastructure.checkpointing.restore import read_transform_signature

    with codecs.reuse_reads():
        weights(checkpoint_path, part, model, policy="exact")
        if apply_checkpoint_quantization(model, checkpoint_path):
            logger.info("Fake-quantization of the compress_ptq checkpoint attached")
        stamped = read_transform_signature(checkpoint_path)
    logger.info("Checkpoint loaded successfully")

    # Strict train<->infer transform parity: the signature the run stamped at save time.
    signature = enforce_train_infer_parity(config, stamped)
    logger.info("[STRICT-PARITY] Transform signature %s… — inference proceeds.", signature[:16])
    return model, signature


def load_model(
    config: TrainingSettings,
    checkpoint_path: Path,
    device_obj: torch.device,
    *,
    paradigm: str,
    multi_stage: bool,
    part: str,
) -> LoadedModel:
    """Build the model, load ``part`` of the checkpoint into it and create its strategy."""
    if multi_stage:
        raise ConfigurationError(
            "inference of a multi-stage arm is not implemented: MultiTrainingStrategy cannot "
            "load a checkpoint outside training. Run its stages as a chain (`infer --chain`), each "
            "with part: stage:<name>."
        )
    logger.info(f"Creating model: {config.model.model_type}")

    # Weights, quantization, signature and gate come from one read of the file.
    with codecs.reuse_reads():
        model, _infer_sig = load_checked(config, checkpoint_path, device_obj, part=part)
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

    return LoadedModel(config, Path(checkpoint_path), model, strategy, gate, paradigm, multi_stage)


def refuse_unserved_at_predict(config: Any, strategy: Any, acceleration: float | None) -> None:
    """Raise for a per-file feature the director route does not serve, before any file is read."""
    from spectramr.infrastructure.training.strategies.mixins.recorrupted_inference import (
        resolve_recorrupted_inference,
    )

    if config.validation is not None and config.validation.export_kspace:
        raise ConfigurationError(
            "validation.export_kspace is read by the held-out test pass only; plain infer writes "
            "no k-space. Run `spectramr infer --test-split -O validation.export_kspace=true`."
        )
    if acceleration is not None and getattr(strategy, "rung_process", None) is None:
        raise ConfigurationError(
            f"--acceleration={acceleration:g} was given, but {type(strategy).__name__} has no "
            "cold-diffusion forward process to degrade the input with."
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
