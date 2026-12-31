"""The self-supervised objective of a reconstruction network at inference: its prediction as k-space,
against the k-space the loader served."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig
from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig
from spectramr.core.metrics.coil_manifold import as_complex_coils
from spectramr.data.batch_fields import batch_tensor
from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.data.stage_common.stage_keys import COIL_MAPS_KEY
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference.adaptation import ItemAdapter
from spectramr.infrastructure.inference.inference_factory import SINGLE_FORWARD_FAMILIES
from spectramr.infrastructure.optimization.tto.weight_objectives import resolve_objective
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.robust_ssdu import image_of
from spectramr.infrastructure.training.utils.domain_inference import loader_serves_kspace
from spectramr.models.losses.registry import create_loss

__all__ = ["MeasuredObjective", "as_measured", "refuse_unadaptable"]


def refuse_unadaptable(
    config: Any, family: str, adaptation: InferenceAdaptationConfig, measured: Any = None
) -> None:
    """Raise, before a model is built, for an arm that cannot be adapted. ``measured``: the settings
    whose loader serves the k-space, ``config`` itself by default."""
    where = f"adaptation ({adaptation.objective})"
    if adaptation.objective == "replay":
        raise ConfigurationError(
            f"{where} replays the tissue maps of a session; its input is a session file"
        )
    if family not in SINGLE_FORWARD_FAMILIES:
        raise ConfigurationError(
            f"{where} differentiates one forward pass; the {family!r} inference is a sampler"
        )
    if not loader_serves_kspace(config if measured is None else measured):
        raise ConfigurationError(
            f"{where} needs measured k-space, and the arm's loader serves images: "
            "data.domain.output: kspace serves k-space"
        )
    plan = NormalizationPlan.from_config(config)
    if plan.kspace.enabled and plan.kspace.log_scaling:
        raise ConfigurationError(f"{where}: data.processing.enable_log_scaling is not linear")
    if plan.image is not None and plan.image.enabled:
        raise ConfigurationError(
            f"{where}: data.processing.normalization_type={plan.image_type!r} scales the input and "
            "the target separately, so the network's output is not in the units of the measurement"
        )


def as_measured(
    output: torch.Tensor, measured: torch.Tensor, domain: str, maps: torch.Tensor | None
) -> torch.Tensor:
    """``output`` as the k-space of the coils of ``measured`` ``[B, C, H, W]``."""
    if not output.is_complex() and output.shape[1] % 2:
        raise ConfigurationError(
            f"adaptation: the network returns {output.shape[1]} real channel(s); a magnitude image "
            "has no phase, so its k-space cannot be compared with the measured one"
        )
    value = as_complex_coils(output, name="the prediction")
    if domain == "image":
        if value.shape[1] == 1 and measured.shape[1] > 1:
            if maps is None:
                raise ConfigurationError(
                    f"adaptation: one image against {measured.shape[1]} coils needs the batch's "
                    f"{COIL_MAPS_KEY!r}"
                )
            value = maps.to(value.device) * value
        value = fft2c(value)
    if value.shape != measured.shape:
        raise ConfigurationError(
            f"adaptation: the predicted k-space is {tuple(value.shape)}, the measured one "
            f"{tuple(measured.shape)}"
        )
    return value


class MeasuredObjective:
    """Builds the objective of each batch and adapts the network of ``strategy`` to it."""

    def __init__(self, config: Any, strategy: Any, adaptation: InferenceAdaptationConfig) -> None:
        self.strategy = strategy
        self.adapter = ItemAdapter(strategy.model, adaptation)
        declared = getattr(config.training, "spectra_tta", None) or SpectraTTAConfig()
        block = declared.model_copy(update={"objective": adaptation.objective})
        consistency = create_loss("kspace_consistency_tta", pred_is_kspace=True)
        self._objective = resolve_objective(adaptation.objective)(block, consistency)

    def on(
        self, item: str, x: torch.Tensor, batch: Mapping[str, Any], kwargs: dict[str, Any]
    ) -> Any:
        """The context in which the network is adapted to ``batch``, whose network input is ``x``."""
        measured = as_complex_coils(batch["input"], name="the served k-space").to(x.device)
        # What the file or the loader's mask left out is zero in every coil.
        omega = (measured.abs().amax(1, keepdim=True) > 0).to(measured.real.dtype)
        maps = batch_tensor(batch, COIL_MAPS_KEY)
        if self._objective.needs_image_input:
            self._check_zero_filled(x, measured)
        domain = self.strategy.output_domain

        def forward(value: torch.Tensor) -> torch.Tensor:
            output = self.strategy.forward_tensor(value, **kwargs)
            return as_measured(output, measured, domain, maps)

        def objective(draws: torch.Generator) -> torch.Tensor:
            return self._objective.loss(forward, x, measured, omega, draws)

        return self.adapter.on(item, objective)

    def _check_zero_filled(self, x: torch.Tensor, measured: torch.Tensor) -> None:
        image = image_of(measured, None, None) if measured.shape[1] == 1 else None
        if (
            image is None
            or image.shape != x.shape
            or (image - x).abs().amax() > 1e-4 * image.abs().amax()
        ):
            raise ConfigurationError(
                f"adaptation ({self.adapter.config.objective}) feeds the network zero-filled complex "
                "images of one coil, and this arm's network is fed something else"
            )
