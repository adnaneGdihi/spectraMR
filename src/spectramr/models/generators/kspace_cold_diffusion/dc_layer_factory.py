"""The data-consistency layer factory of the k-space generator."""

import logging
from collections.abc import Callable, Mapping
from typing import Any

from torch import nn

from spectramr.infrastructure.physics.data_consistency import (
    OFF_GRID_DC_METHODS,
    AdaptiveDataConsistency,
    HardDataConsistency,
    NoiseAdaptiveDataConsistency,
    NoiseAdjustedDataConsistency,
    SoftDataConsistency,
    TargetAwareFSDC,
)
from spectramr.infrastructure.physics.dc_plan import (
    DCPlan,
)
from spectramr.infrastructure.physics.kan_data_consistency import (
    KANAdaptiveDataConsistency,
)
from spectramr.infrastructure.physics.nufft_process_dc import NUFFTSampleDataConsistency
from spectramr.infrastructure.physics.whitened_guard_dc import WhitenedGuardDataConsistency
from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency

logger = logging.getLogger(__name__)


def dc_layer_model_kwargs(model_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The ``build_dc_layer`` arguments an arm declares in ``model.model_kwargs``.

    One reader for the generator and the stress harness, so both build the arm's own
    KAN-DC and TA-FSDC layers rather than the defaults.
    """
    return {
        "kan_dc_kwargs": dict(model_kwargs.get("kan_dc_kwargs") or {}),
        "ta_fsdc_acs_taper": model_kwargs.get("ta_fsdc_acs_taper"),
        "wiener_learnable_beta": model_kwargs.get("wiener_learnable_beta"),
        "wiener_floor": model_kwargs.get("wiener_floor"),
    }


def build_dc_layer(
    plan: DCPlan,
    *,
    dc_weight: float,
    log_scaled: bool,
    train_noise_level: float = 0.0,
    eval_noise_level: float = 0.0,
    noise_type: str = "gaussian",
    center_fraction: float = 0.08,
    target_channels: int | None = None,
    kan_dc_kwargs: Mapping[str, Any] | None = None,
    ta_fsdc_acs_taper: str | None = None,
    wiener_learnable_beta: bool | None = None,
    wiener_floor: str | None = None,
    guard_radius: float | None = None,
    process: Any = None,
) -> nn.Module:
    """The layer ``plan`` names (``dc_plan.dc_layer_plan``) -- the one place it is constructed.

    The generator and the reverse-loop stress harness both build through here, so a
    diagnostic exercises the layer an arm actually runs. ``dc_weight`` means a different
    thing per method (soft lambda; Wiener/noise beta; TA-FSDC HF logit; NUFFT blend);
    hard DC takes none, because replacement is weight 1 by construction. Which layer,
    its noise basis and every refusal are the plan's; this keeps only the constructor
    table. ``process`` is the forward process: the NUFFT layer reads its trajectory,
    density weights and published sample measurement.
    """
    if plan.layer in OFF_GRID_DC_METHODS and process is None:
        raise ValueError(f"dc_method={plan.layer!r} needs the off-grid forward process.")
    builders: dict[str, Callable[[], nn.Module]] = {
        "soft": lambda: SoftDataConsistency(lambda_init=dc_weight, log_scaled=log_scaled),
        "noise_adjusted": lambda: NoiseAdjustedDataConsistency(
            beta=dc_weight, log_scaled=log_scaled
        ),
        "adaptive": lambda: AdaptiveDataConsistency(log_scaled=log_scaled),
        "kan_adaptive": lambda: KANAdaptiveDataConsistency(
            **dict(kan_dc_kwargs or {}), log_scaled=log_scaled
        ),
        "noise_adaptive": lambda: NoiseAdaptiveDataConsistency(
            beta=dc_weight, log_scaled=log_scaled
        ),
        "wiener_gain": lambda: WienerGainDataConsistency(
            log_scaled=log_scaled,
            beta=dc_weight,
            learnable_beta=True if wiener_learnable_beta is None else wiener_learnable_beta,
            floor="absolute" if wiener_floor is None else wiener_floor,
        ),
        "hard": lambda: HardDataConsistency(
            train_noise_level=train_noise_level,
            eval_noise_level=eval_noise_level,
            noise_type=noise_type,
        ),
        "target_aware_fsdc": lambda: TargetAwareFSDC(
            target_channels=int(target_channels),
            center_fraction=center_fraction,
            hf_lambda=dc_weight,
            acs_taper=ta_fsdc_acs_taper,
            log_scaled=log_scaled,
        ),
        "whitened_guard": lambda: WhitenedGuardDataConsistency(
            guard_radius=float(guard_radius), log_scaled=log_scaled, noise_basis=plan.basis
        ),
        "nufft_sample": lambda: NUFFTSampleDataConsistency(process, blend=dc_weight),
    }
    if plan.layer not in builders:
        raise ValueError(f"dc_method={plan.layer!r} has no DC layer; known: {sorted(builders)}.")
    return builders[plan.layer]()
