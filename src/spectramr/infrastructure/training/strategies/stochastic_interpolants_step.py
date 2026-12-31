"""Step bodies of :class:`StochasticInterpolantsStrategy`."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    LossTerm,
    Prediction,
    PreparedInputs,
)
from spectramr.infrastructure.training.strategies.listed_loss_build import pair_term


def velocity_term(self: Any, column: str) -> LossTerm:
    """The predicted velocity against the interpolant's own, logged as ``column``."""
    return pair_term(
        self,
        column,
        "velocity_matching",
        lambda ctx: (ctx.prediction.output, ctx.prepared.batch_context["true_velocity"]),
    )


def declare_interpolant(self: Any, i_t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor) -> None:
    """Declare the tensor the network is fed."""
    # The model is fed the stochastic interpolant, formed here and never
    # leaving the step -- so ``first_steps/input_prepared``, captured
    # before the forward pass, is not it. Declare the real one; the wrapper
    # emits it under ``diffusion_step`` (non-negotiable 14).
    self._declare_model_input(
        {"model_input": i_t, "source_x0": x0, "target": x1},
        # Explicit and empty: none of these is k-space by NAME. The
        # canonical keys are unioned in from the config SSOT when the arm
        # declares k-space data, which is safe here because the interpolant
        # is a linear combination of tensors in the arm's own domain.
        in_kspace_keys=set(),
        extra={
            "model_input_key": "model_input",
            "note": (
                "Stochastic interpolants feed "
                "I_t = (1 - t) * x0 + t * x1 + sigma(t) * z, formed inside "
                "this step -- the sigma(t) * z term is what distinguishes it "
                "from the deterministic flow-matching path. "
                "'first_steps/input_prepared' is PRE-interpolation."
            ),
        },
    )


def endpoint_pair(prepared: PreparedInputs, prediction: Prediction) -> LossInputs:
    """The endpoint estimate the declared image losses grade, against ``x1``."""
    # I_t + (1-t)*v_true = x1 + (sigma + (1-t)*sigma_dot)*z, so that noise term is subtracted
    # to leave an endpoint estimate whose error is (1-t)*(pred - true_velocity).
    ctx = prepared.batch_context
    t, sigma_t, sigma_dot = ctx["t"], ctx["sigma_t"], ctx["sigma_dot"]
    x1_hat = (
        prepared.model_input
        + (1 - t) * prediction.output
        - (sigma_t + (1 - t) * sigma_dot) * ctx["z"]
    )
    return LossInputs(pred=x1_hat, target=ctx["target"])
