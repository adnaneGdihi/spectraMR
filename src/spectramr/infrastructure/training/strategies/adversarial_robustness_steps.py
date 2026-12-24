"""Validation-attack body of AdversarialRobustnessStrategy, moved out of the class file."""

from __future__ import annotations

import logging
from typing import Any

import torch

from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.robustness_metrics import _psnr
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    apply_pre_loss_target,
    apply_pre_model,
)

from .mixins.validation_context import fold_depth
from .validation_chunking import reconstruction_output

logger = logging.getLogger(__name__)


def attack_validation_metrics(
    self: Any,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    batch_context: dict[str, Any] | None,
) -> dict[str, float]:
    if self.validation_reads_context_measurement:
        raise ValueError(
            f"{type(self).__name__} reads its measurement from the batch context, so a "
            "PGD on the tensor handed to the forward would perturb an ignored input."
        )
    x = apply_pre_model(self.adapter_chains, input_batch)
    target = apply_pre_loss_target(self.adapter_chains, target_batch)
    ctx = batch_context or {"use_dc": False, "measured_kspace": None}

    def forward(z: torch.Tensor) -> torch.Tensor:
        return fold_depth(reconstruction_output(self._validation_forward(z, ctx)))[0]

    target = fold_depth(target)[0]
    with torch.no_grad():
        clean = forward(x).to(target.device)
    drop_metric = MetricsRegistry.get(
        "adversarial_psnr_drop", epsilon=self.epsilon, steps=self.attack_steps
    )
    drop = float(drop_metric(clean, target, model=forward, model_input=x))
    clean_psnr = _psnr(clean, target)
    radius = self._radius_metric()(context=MetricContext(reconstructor=forward), model_input=x)
    return {
        "val_attack_clean_psnr": clean_psnr,
        "val_attack_psnr": clean_psnr - drop,
        "val_attack_psnr_drop": drop,
        "val_attack_certified_radius": float(radius),
    }
