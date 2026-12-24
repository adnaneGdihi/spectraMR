"""Acquisition-vector readers and the LCAH loss of the hypernetwork strategy, moved out of the class file."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F

from spectramr.config.schemas.training.acq_hypernetwork import ACQUISITION_VECTOR_FIELDS

logger = logging.getLogger(__name__)

#: Batch key of the per-sample header dict that ``data.acquisition_metadata`` emits.
ACQUISITION_METADATA_KEY = "acquisition_metadata"


def acquisition_vector(batch: Any, acquisition_key: str = "acquisition") -> torch.Tensor:
    r"""The ``[B, 5]`` acquisition vector :math:`(\mathrm{TE},\mathrm{TR},\mathrm{TI},\alpha,B_0)`.

    Read from ``batch[acquisition_key]`` when the pipeline supplies the vector
    directly, else stacked from the ``acquisition_metadata`` dict that
    ``data.acquisition_metadata.enabled`` attaches to every sample (collated as
    one dict of columns, or one dict per sample), in the
    :data:`ACQUISITION_VECTOR_FIELDS` order.

    Raises:
        KeyError: when the batch carries neither, or the dict lacks a field. The
            hypernetwork has no meaningful behaviour without the vector, so this
            raises rather than substituting zeros (pitfall #9).
    """
    if acquisition_key in batch:
        return batch[acquisition_key]
    meta = batch.get(ACQUISITION_METADATA_KEY) if hasattr(batch, "get") else None
    # The image collate passes non-tensor values through as one dict per sample.
    if isinstance(meta, list | tuple) and meta and all(isinstance(m, dict) for m in meta):
        meta = {k: [m[k] for m in meta] for k in meta[0] if all(k in m for m in meta)}
    if not isinstance(meta, dict):
        keys = sorted(batch) if hasattr(batch, "keys") else type(batch).__name__
        raise KeyError(
            f"LCAH requires the acquisition vector under batch key '{acquisition_key}' "
            f"or a '{ACQUISITION_METADATA_KEY}' dict; got keys {keys!r}. Enable "
            "`data.acquisition_metadata` so the pipeline emits it."
        )
    columns = []
    for field in ACQUISITION_VECTOR_FIELDS:
        name = field.upper()
        if name not in meta:
            raise KeyError(
                f"'{ACQUISITION_METADATA_KEY}' lacks '{name}' (has {sorted(meta)!r}); "
                "list it under data.acquisition_metadata.fields."
            )
        columns.append(torch.as_tensor(meta[name], dtype=torch.float32).reshape(-1))
    return torch.stack(columns, dim=-1)


def require_finite_acquisition(phi: torch.Tensor) -> None:
    """Raise when the vector carries NaN, the lenient metadata reader's stand-in for a missing field."""
    if not bool(torch.isfinite(phi).all()):
        raise ValueError(
            "LCAH acquisition vector is not finite: the metadata source supplied no value "
            "for at least one of TE/TR/TI/FA/B0 (strict=false falls back to NaN). Point "
            "data.acquisition_metadata.source at a reader that has the scan header, or "
            "give the field under data.acquisition_metadata.defaults."
        )


def compute_lcah_loss(
    model: Any,
    batch: dict[str, Any],
    *,
    acquisition_key: str = "acquisition",
    lambda_l1: float = 1.0,
    lipschitz_weight: float = 0.0,
    lipschitz_target: float | None = None,
) -> dict[str, torch.Tensor]:
    r"""L1 reconstruction under acquisition conditioning, plus a Lipschitz budget.

    Args:
        model: An :class:`LCAHEncoder`-like module accepting ``(x, acquisition)``
            and exposing ``lipschitz_hyper()`` / ``lipschitz_target()``.
        batch: Mapping with ``input``, ``target`` and the acquisition vector.
        acquisition_key: Batch key carrying the ``[B, acq_dim]`` vector.
        lambda_l1: Weight on the L1 reconstruction term.
        lipschitz_weight: Weight on the Lipschitz-budget hinge (0 disables).
        lipschitz_target: Budget for the product ``L_w * L_h``.

    Returns:
        Loss dict with ``loss_total`` plus the grad-carrying
        ``prediction``/``target_image`` pair consumed by the loss-SSOT seam.

    Raises:
        KeyError: when the acquisition vector is absent from the batch. The
            hypernetwork has no meaningful behaviour without it, so this raises
            rather than substituting zeros (pitfall #9).
    """
    x = batch["input"]
    y = batch["target"]
    phi = _batched(acquisition_vector(batch, acquisition_key), x)
    pred = model(x, phi)

    loss_l1 = F.l1_loss(pred, y)
    out: dict[str, torch.Tensor] = {
        "loss_total": lambda_l1 * loss_l1,
        "loss_l1": loss_l1,
        "prediction": pred,
        "target_image": y,
    }

    if lipschitz_weight > 0.0 and lipschitz_target is not None:
        # Differentiable surrogate for the spectral-norm product: the power
        # iteration inside `spectral_norm_product` is detached, so penalise the
        # Frobenius-norm product instead, which upper-bounds it and carries grad.
        product = torch.ones((), device=pred.device, dtype=pred.dtype)
        for param in model.parameters():
            if param.ndim >= 2:
                product = product * param.flatten(1).norm()
        penalty = F.relu(product - lipschitz_target)
        out["loss_total"] = out["loss_total"] + lipschitz_weight * penalty
        out["loss_lipschitz_budget"] = penalty

    return out


def _batched(phi: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Broadcast a shared ``[acq_dim]`` vector over the batch, on ``x``'s device and dtype."""
    phi = phi.to(device=x.device, dtype=x.dtype)
    if phi.ndim == 1:
        phi = phi.unsqueeze(0).expand(x.shape[0], -1)
    return phi


def require_block_matches_model(cfg: Any, built_layers: int | None, model_type: str | None) -> None:
    """Raise when ``training.acq_hypernetwork`` names a network other than the built one.

    The model is built from ``model.model_type`` / ``model.model_kwargs``; the block's
    ``target_backbone`` and ``hyper_layers`` describe the same network, so a
    disagreement would report a depth or backbone that was not trained.
    """
    if model_type is not None and cfg.target_backbone != model_type:
        raise ValueError(
            f"training.acq_hypernetwork.target_backbone={cfg.target_backbone!r} but "
            f"model.model_type={model_type!r}; they must name the same model."
        )
    if built_layers is not None and int(cfg.hyper_layers) != int(built_layers):
        raise ValueError(
            f"training.acq_hypernetwork.hyper_layers={cfg.hyper_layers} but the model is "
            f"built with hyper_layers={built_layers}; set model.model_kwargs.hyper_layers "
            "to match."
        )
