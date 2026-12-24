"""Constructor-time knob reading of :class:`IBActiveAcquisitionStrategy`."""

from __future__ import annotations

import logging
from typing import Any

import torch

from spectramr.config.schemas.training.strategy_knobs_2026_08 import (
    IBActiveAcquisitionTrainingConfigSchema,
)
from spectramr.infrastructure.training.strategies.ib_acquisition_policy import LinePrior
from spectramr.infrastructure.training.strategies.ib_active_acquisition_select import VALID_MODES

logger = logging.getLogger(__name__)


def configure_ib(self: Any, config: Any) -> None:
    """Read, validate and announce the IB knobs and the phase-encode axis."""
    ib = config.training.ib_active_acquisition or IBActiveAcquisitionTrainingConfigSchema()
    self.beta = float(ib.beta)
    self.mode = str(ib.mode)
    if self.mode not in VALID_MODES:
        msg = (
            f"IBActiveAcquisitionStrategy: unknown mode {self.mode!r}; "
            f"expected one of {sorted(VALID_MODES)}."
        )
        raise ValueError(msg)
    if self.mode == "nonlinear":
        raise ValueError(
            "IBActiveAcquisitionStrategy: mode 'nonlinear' scores lines with a diffusion "
            "score model, and this strategy builds none for its validation rollout. Use "
            "mode: linear_gaussian."
        )
    self.acceleration = float(ib.acceleration)
    self.center_fraction = float(ib.center_fraction)
    acquisition = getattr(config.data, "acquisition", None)
    if acquisition is None:
        raise ValueError(
            "IBActiveAcquisitionStrategy masks phase-encode lines and needs "
            "data.acquisition.phase_encode_axis; the arm declares no data.acquisition block."
        )
    self.phase_encode_axis = int(acquisition.phase_encode_axis)
    self.acquired_pe_lines = acquisition.acquired_pe_lines
    self.acquired_lines_record: dict[str, object] = {}
    self.line_prior = LinePrior()
    self._policy_masks: dict[str, torch.Tensor] | None = None
    self._policy_key: tuple[int, int] | None = None
    self._val_generator: torch.Generator | None = None
    self._missing_prior_reported = False
    self._noise_signal_corr: float | None = None
    logger.info(
        "[ib_active_acquisition] mode=%s beta=%g acceleration=%g center_fraction=%g "
        "phase_encode_axis=%d; training masks are drawn in-strategy before pre_model.",
        self.mode,
        self.beta,
        self.acceleration,
        self.center_fraction,
        self.phase_encode_axis,
    )
