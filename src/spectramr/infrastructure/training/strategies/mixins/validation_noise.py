"""``MetricContext.noise_cov`` on the shared validation path, in the units the metrics score.

The scored prediction and target are the loader's k-space divided by ``kspace_scale``.
Two existing owners already carry the raw noise level into those units, and this module
reuses them rather than deriving a third:

* ``data.r2r_covariance_source`` (``target_mode: r2r``):
  :func:`~.recorrupted_covariance.model_unit_covariance`, the ``Sigma_n`` recorrupted
  inference draws from (the committed M4Raw matrix, or the batch's own
  ``noise_covariance`` when self-calibrated), over ``kspace_scale^2``.
* ``physics.data_consistency.noise_sigma_source``: ``F F^H`` of
  :func:`~.residual_ensemble_seam.noise_factor` at the DC layer's sigma
  (:func:`~spectramr.infrastructure.physics.coil_basis.measurement_noise_sigma`), the
  factor k-space cold diffusion scores with: the committed unit Cholesky factor, or ``I``
  when whitened.

An arm declaring both is accepted only when both name the committed matrix; any other
pair can describe different covariances and is refused, naming both keys. The committed
matrix describes the four physical M4Raw coils, so an arm that compresses, combines or
otherwise remaps coils (``data.coils.processing_mode`` other than ``none``) is refused
with it. Among strategies that score in their own step only k-space cold diffusion
supplies ``noise_cov`` (``DiffusionTrainingStrategy._scoring_noise_covariance``).
:func:`noise_covariance_refusal` is what the fatal ``noise_covariance_supplied`` health
check reads.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from spectramr.config.schemas.data import M4RAW_DATASET_TYPES
from spectramr.config.schemas.model import is_kspace_cold_diffusion
from spectramr.core.metrics.coil_manifold import as_complex_coils
from spectramr.data.batch_types import align_scale_to_batch
from spectramr.data.plane_spec.coil_plan import coil_mode_of
from spectramr.infrastructure.physics.coil_basis import (
    measurement_noise_sigma,
    supplies_noise_sigma,
)
from spectramr.infrastructure.physics.dc_settings import noise_sigma_source
from spectramr.infrastructure.training.strategies.mixins.recorrupted_covariance import (
    model_unit_covariance,
)
from spectramr.infrastructure.training.strategies.mixins.validation_context import (
    batch_tensor,
)
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import noise_factor
from spectramr.infrastructure.training.utils.kspace_view import log_scaling_enabled

__all__ = [
    "NOISE_COV_FIELD",
    "metrics_needing_noise_cov",
    "noise_covariance_refusal",
    "validation_noise_covariance",
]

NOISE_COV_FIELD = "noise_cov"
_R2R_KEY = "data.r2r_covariance_source"
_DC_KEY = "physics.data_consistency.noise_sigma_source"


def metrics_needing_noise_cov(names: Iterable[str]) -> tuple[str, ...]:
    """The registered names among ``names`` that declare ``needs=(..., "noise_cov")``."""
    from spectramr.core.metrics.registry import MetricsRegistry

    return tuple(
        n
        for n in names
        if MetricsRegistry.is_registered(n) and NOISE_COV_FIELD in MetricsRegistry.needs(n)
    )


def _r2r_source(config: Any) -> str | None:
    """``data.r2r_covariance_source`` where it is read (``target_mode: r2r``), else None."""
    data = getattr(config, "data", None)
    if getattr(data, "target_mode", None) != "r2r":
        return None
    return str(data.r2r_covariance_source)


def _dc_source(config: Any) -> str | None:
    source = noise_sigma_source(config)
    return source if supplies_noise_sigma(source) else None


def _scores_on_shared_path(strategy_cls: type | None) -> bool:
    from spectramr.infrastructure.training.strategies.mixins.model_validation import (
        ModelValidationMixin,
    )

    return strategy_cls is not None and issubclass(strategy_cls, ModelValidationMixin)


def noise_covariance_refusal(config: Any, strategy_cls: type | None) -> str | None:
    """Why this arm cannot supply ``noise_cov`` in the scored units, or None when it can."""
    r2r, dc = _r2r_source(config), _dc_source(config)
    if r2r is not None and dc is not None and not (r2r == dc == "committed"):
        return (
            f"{_R2R_KEY}={r2r!r} and {_DC_KEY}={dc!r} can describe different noise "
            "covariances; declare one, or both as 'committed'."
        )
    data = getattr(config, "data", None)
    dataset_type = getattr(data, "dataset_type", None)
    if "committed" in (r2r, dc):
        if dataset_type not in M4RAW_DATASET_TYPES:
            return (
                f"the committed covariance was measured on M4Raw and data.dataset_type is "
                f"{dataset_type!r}; it does not describe this scanner's noise."
            )
        mode = coil_mode_of(data, "none")
        if mode != "none":
            return (
                f"the committed covariance describes the physical M4Raw coils and "
                f"data.coils.processing_mode is {mode!r}; the served coils are not those."
            )
    if not _scores_on_shared_path(strategy_cls):
        name = getattr(strategy_cls, "__name__", "the unresolved strategy")
        model_type = config.model.model_type
        if not is_kspace_cold_diffusion(model_type):
            return (
                f"{name} scores validation in its own step, and only k-space cold diffusion "
                f"builds noise_cov there; model.model_type is {model_type!r}."
            )
        if dc is None:
            return (
                f"{name} builds noise_cov only from {_DC_KEY} ('committed' or 'whitened'); "
                "it is not declared."
            )
        return None
    if r2r is None and dc is None:
        return (
            f"no noise level is declared: set {_R2R_KEY} (target_mode: r2r) or {_DC_KEY} "
            "('committed' on M4Raw, 'whitened' with data.coils.whitening.enabled)."
        )
    if log_scaling_enabled(config):
        return (
            "the k-space is log1p-compressed (data.processing enable_log_scaling), where "
            "measurement noise is not additive and has no covariance."
        )
    return None


def validation_noise_covariance(config: Any, batch_data: Any, like: torch.Tensor) -> torch.Tensor:
    """``[N, C, C]`` complex noise covariance for the ``N`` slices of k-space ``like``.

    Raises:
        ValueError: no noise level is declared, or the batch carries no ``kspace_scale``.
    """
    coils = as_complex_coils(like, name="prediction")
    r2r, dc = _r2r_source(config), _dc_source(config)
    if r2r is not None:
        return model_unit_covariance(batch_data, r2r, coils).to(coils.dtype)
    if dc is None:
        raise ValueError(f"noise_cov cannot be supplied: neither {_R2R_KEY} nor {_DC_KEY}.")
    scale = batch_tensor(batch_data, "kspace_scale")
    if scale is None:
        raise ValueError(
            "noise_cov is the raw noise level over the loader's kspace_scale, and the "
            "validation batch carries no `kspace_scale`."
        )
    scale = align_scale_to_batch(scale, coils.shape[0], field="kspace_scale", device=coils.device)
    num = coils.shape[1]
    sigma = measurement_noise_sigma(dc, scale, num, str(config.data.dataset_type))
    factor = noise_factor(dc, sigma, num).to(device=coils.device, dtype=coils.dtype)
    return factor @ factor.mH
