"""Configuration and loss computer of CalibratedQMapStrategy."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.strategies.owned_param_groups import add_owned_param_group
from spectramr.infrastructure.training.strategies.qmap_conformal import SubjectResiduals
from spectramr.infrastructure.training.strategies.qmap_gauge_prior import (
    gain_ratio_penalty,
    gain_ratio_penalty_from_gains,
    gain_ratio_prior,
)
from spectramr.infrastructure.training.strategies.qmap_rep_split import (
    power_projected_gains,
    repetition_loss,
)
from spectramr.infrastructure.training.strategies.qmap_settings import resolve_calibrated_qmap
from spectramr.models.losses.computers.base import LossOutput
from spectramr.models.losses.entry_kwargs import resolve_entry_kwargs
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.weights import listed_entry_kwargs

CONTRASTS = ("T1", "T2", "FLAIR")
_SIGNAL_FLOOR = 3.0  # noise units: a voxel above 3 sigma carries signal


class RenderLoss:
    """The render loss and gauge prior as the step's loss computer; it logs the total alone."""

    def __init__(self, strategy: Any) -> None:
        self._strategy = strategy

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        *,
        renders: list[torch.Tensor],
        x: torch.Tensor,
        noise_power: torch.Tensor | None,
        masks: list[torch.Tensor],
        **_: Any,
    ) -> LossOutput:
        owner, y = self._strategy, target
        if noise_power is not None:
            total = sum(
                repetition_loss(
                    r,
                    x[:, k : k + 1],
                    y[:, k : k + 1],
                    noise_power[:, k],
                    gain2=None if owner._gains is None else owner._gain(k) ** 2,
                    signal_floor=_SIGNAL_FLOOR,
                )
                for k, r in enumerate(renders)
            )
        else:
            total = sum(
                owner._loss(
                    None,
                    y[:, k : k + 1],
                    context={"render": r, "mask": masks[k], "gain": owner._gain(k)},
                )
                for k, r in enumerate(renders)
            )
        prior = owner._gauge_prior
        if prior is not None and noise_power is not None:  # input-fitted gains
            gains = power_projected_gains(renders, x, noise_power, signal_floor=_SIGNAL_FLOOR)
            total = total + gain_ratio_penalty_from_gains(gains, prior)
        elif prior is not None:  # closes the two gain directions (qmap_gauge_prior)
            ys = [y[:, k : k + 1] for k in range(len(CONTRASTS))]
            total = total + gain_ratio_penalty(renders, ys, masks, prior)
        return LossOutput(total=total, components={})


def configure_calibrated_qmap(self: Any) -> None:
    spec = resolve_calibrated_qmap(self.config)
    mode = spec.gain_mode
    kwargs = resolve_entry_kwargs(
        "calibrated_gain_bloch",
        listed_entry_kwargs(self.config.losses, "calibrated_gain_bloch"),
        {"gain_mode": mode},
    )
    self._loss = create_loss("calibrated_gain_bloch", **kwargs)
    self._dropout = spec.contrast_dropout
    self._gauge_prior = gain_ratio_prior(spec.gain_ratio_prior)
    self._residuals = SubjectResiduals()
    self._gains: torch.Tensor | None = None
    self._log_global_gain: nn.Parameter | None = None
    self._gain_initialised = False
    self._protocol: list[dict[str, float]] | None = None
    self._wm: dict[str, list[tuple[float, float]]] = {}
    if mode != "calibrated":
        return
    if RankUtility.get_world_size() > 1:
        # The global gain is a bare parameter outside the wrapped generator, so DDP and
        # FSDP never reduce its gradient and each rank would learn a different scale.
        raise ValueError(
            "gain_mode='calibrated' is single-process: its global gain is not synchronised "
            "across ranks. Use gain_mode='projected' or run on one process."
        )
    gains = dict(spec.series_gain or {})  # the schema requires all three, each > 0
    self._gains = torch.tensor([float(gains[c]) for c in CONTRASTS], device=self.device)
    # The gate fixes gain ratios; apparent PD is bounded to [0, 1] while the images
    # are in noise units, so one global scale is learned (the gauge PD keeps anyway).
    # Set from the first batch's data scale; decay would pull it back towards 1.
    self._log_global_gain = nn.Parameter(torch.zeros((), device=self.device))
    add_owned_param_group(
        self,
        self.env.opt_g,
        {"params": [self._log_global_gain], "name": "global_gain", "weight_decay": 0.0},
        owner="its global gain",
    )
