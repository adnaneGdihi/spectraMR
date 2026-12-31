"""The further terms of the universal mapping network (``training.multi_parameter.universal``)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.signal_models.contrast_formulas import formula_of
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.multi_param.universal_heads import ERROR_OUTPUTS

from .multi_param_acquisition import LIKELIHOODS
from .multi_param_contrast_sets import contrast_present
from .multi_param_drawn_timing import check_drawn_timing
from .multi_param_replay import check_simulator, fitted_gain, replay_loss, simulator_check
from .multi_param_terms import item_weights, table_field

__all__ = [
    "check_universal",
    "contrast_loss",
    "read_request",
    "term_keys",
    "universal_block",
    "universal_losses",
    "verification",
]

#: Block of ``universal`` to the network attribute that is set when the output exists.
_OUTPUT_OF = {
    "synthesis": "synthesis",
    "errors": "errors",
    "healthy": "healthy",
    "sharpening": "sharpening",
}


def universal_block(cfg: Any) -> Any:
    """``cfg.universal``; raises when the arm declares none."""
    block = getattr(cfg, "universal", None)
    if block is None:
        raise ValueError("this network has further outputs; training.multi_parameter.universal")
    return block


def check_universal(network: Any, cfg: Any, data: Any = None) -> None:
    """An output without its term is untrained, a term without its output reads nothing."""
    check_drawn_timing(network, cfg, data)
    block = getattr(cfg, "universal", None)
    for name, attribute in _OUTPUT_OF.items():
        term = getattr(block, name, None)
        if (getattr(network, attribute, None) is not None) != (term is not None):
            raise ValueError(
                f"training.multi_parameter.universal.{name} and the network's model_kwargs for "
                "that output must be set together"
            )
    replay = getattr(block, "replay", None)
    if replay is not None and replay.verify == "simulator":
        check_simulator(getattr(data, "scanner_twin", None), replay.contrasts)


def verification(strategy: Any, pred: dict, batch: Any) -> dict[str, torch.Tensor]:
    """What validation adds to the losses: the replay by the full simulator, when selected."""
    replay = getattr(getattr(strategy._mp_cfg, "universal", None), "replay", None)
    if replay is None or replay.verify != "simulator":
        return {}
    picked = read_request(batch, replay.contrasts, strategy.device)[2]
    config = strategy.config.data.scanner_twin
    return {"val_replay_simulator": simulator_check(config, pred, batch, picked)}


def read_request(
    batch: Any, contrasts: Sequence[int] | None, device: torch.device, *, adc: bool = True
) -> tuple[tuple[str, ...], torch.Tensor, list[int]]:
    """Formula names, ``[B, M, 4]`` TR, TE, TI (ms) and b, and the indices, of the session's
    contrasts. A table read on the host, so nothing waits for the device. ``adc``: whether the maps
    hold one; without it a diffusion-weighted contrast is refused."""
    table = read_batch_field(batch, "acquisition_params")
    observed = read_batch_field(batch, "observed_contrasts")
    if table is None or observed is None or len(table) != observed.shape[1]:
        raise ValueError("a signal formula needs batch['acquisition_params'], one row a contrast")
    picked = list(range(len(table))) if contrasts is None else list(contrasts)
    if max(picked) >= len(table):
        raise ValueError(f"contrasts {picked} of a session of {len(table)}")
    batch_size = observed.shape[0]
    if not adc and any(
        bool((table_field(table, i, "b_s_per_mm2", batch_size, device) > 0).any()) for i in picked
    ):
        raise ValueError("a diffusion-weighted contrast's formula needs model_kwargs.adc_scale")
    params = torch.stack(
        [
            torch.stack(
                [
                    table_field(table, i, k, batch_size, device)
                    for k in ("TR_ms", "TE_ms", "TI_ms", "b_s_per_mm2")
                ],
                dim=1,
            )
            for i in picked
        ],
        dim=1,
    )
    return tuple(formula_of(table[i]) for i in picked), params, picked


def _needed(cfg: Any, batch: Any, name: str, term: str) -> torch.Tensor | None:
    """None for a batch without it under ``partial_truth``: no item is scored."""
    value = read_batch_field(batch, name)
    if value is None and not getattr(cfg, "partial_truth", False):
        raise ValueError(
            f"training.multi_parameter.universal.{term} needs batch[{name!r}]; "
            "partial_truth: true skips it where it is absent"
        )
    return value


def _likelihood(cfg: Any) -> Any:
    """The registered likelihood of ``training.multi_parameter.likelihood``; a term of the further
    outputs uses the Laplace law when the maps use none."""
    kind = getattr(cfg, "likelihood", "none")
    return shared_loss("uncertainty", base_loss_type=LIKELIHOODS.get(kind, "l1"))


def _synthesis(cfg: Any, term: Any, pred: dict, batch: Any) -> torch.Tensor:
    value = pred["synthesis"]
    # A scan episode's inputs are not the requested contrasts, so it names their references.
    reference = read_batch_field(batch, "synthesis_reference")
    if reference is None:
        reference = _needed(cfg, batch, "reference_contrasts", "synthesis")
        if reference is None:
            return value.sum() * 0.0
        if term.contrasts is not None:
            reference = reference[:, term.contrasts]
    reference = reference.to(value.device, value.dtype)
    value = fitted_gain(value, reference, batch, (-2, -1))
    weights = item_weights(batch, torch.ones_like(value), "reference_contrasts")
    if (present := contrast_present(batch, value.device)) is not None:
        picked = present if term.contrasts is None else present[:, term.contrasts]
        weights = weights * picked[:, :, None, None]
    return _likelihood(cfg)(value, reference, pred["synthesis_log_var"], weight=weights)


def _errors(cfg: Any, term: Any, pred: dict, batch: Any) -> torch.Tensor:
    loss, total = _likelihood(cfg), 0.0
    for name, spec in ERROR_OUTPUTS.items():
        if name not in pred:
            continue
        value = pred[name]
        truth = _needed(cfg, batch, spec.truth, "errors")
        if truth is None:
            total = total + value.sum() * 0.0
            continue
        truth = truth.to(value.device, value.dtype)
        weights = item_weights(batch, torch.ones_like(value), spec.truth)
        if spec.spatial:
            mask = read_batch_field(batch, "map_mask")
            weights = weights if mask is None else weights * mask.to(value.device, value.dtype)
        total = total + loss(
            (value - spec.offset) / spec.scale,
            (truth - spec.offset) / spec.scale,
            pred[f"{name}_log_var"],
            weight=weights,
        )
    return cast(torch.Tensor, total)


def _acquired(contrasts: torch.Tensor) -> torch.Tensor:
    """``[B, N_c, 1, 1]``: a withheld contrast reaches the network's outputs as zeros."""
    return contrasts.detach().amax((-2, -1), keepdim=True) > 0


def _sharpening(cfg: Any, term: Any, pred: dict, batch: Any) -> torch.Tensor:
    value = pred["sharp"]
    reference = _needed(cfg, batch, "reference_contrasts", "sharpening")
    if reference is None:
        return value.sum() * 0.0
    reference = reference.to(value.device, value.dtype)
    weights = torch.ones_like(value) * _acquired(pred["contrasts"])
    weights = item_weights(batch, weights, "reference_contrasts")
    return _likelihood(cfg)(value, reference, pred["sharp_log_var"], weight=weights)


def _replay(cfg: Any, term: Any, pred: dict, batch: Any) -> torch.Tensor:
    request = read_request(batch, term.contrasts, pred["t1_ms"].device, adc="adc" in pred)
    error = replay_loss(pred, batch, request, read_batch_field(batch, "replay_held"))
    held = item_weights(batch, torch.ones_like(error), "contrast_kspace")
    return (error * held).sum() / held.sum().clamp_min(1.0)


def _healthy(cfg: Any, term: Any, pred: dict, batch: Any) -> torch.Tensor:
    value = pred["healthy_mean"]
    lesion = _needed(cfg, batch, "lesion_mask", "healthy")
    if lesion is None:
        return value.sum() * 0.0
    healthy = lesion.to(value.device).flatten(1).amax(1) == 0
    weights = torch.ones_like(value) * healthy[:, None, None, None]
    weights = item_weights(batch, weights, "lesion_mask")
    target = pred["contrasts"].detach()
    weights = weights * _acquired(target)
    return _likelihood(cfg)(value, target, pred["healthy_log_var"], weight=weights)


def contrast_loss(
    cfg: Any, pred: dict, batch: Any, present: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean absolute error of the reconstructions, over the items that hold a reference."""
    reference = read_batch_field(batch, "reference_contrasts")
    partial = getattr(cfg, "partial_truth", False)
    if "contrasts" not in pred or (reference is None and not partial):
        raise ValueError(
            "training.multi_parameter.contrast_weight needs a network that returns "
            "'contrasts' and a batch with 'reference_contrasts'"
        )
    if reference is None:
        return pred["contrasts"].sum() * 0.0
    if present is not None:
        reference = reference * present[:, :, None, None]
    ones = torch.ones_like(reference)
    held = item_weights(batch, ones, "reference_contrasts")
    if held is ones:  # plain L1, so an arm without flags keeps its bits
        return shared_loss("l1")(pred["contrasts"], reference)
    return shared_loss("masked_l1")(pred["contrasts"], reference, weights=held)


#: Block of ``universal`` to its term.
_TERMS: dict[str, Callable[..., torch.Tensor]] = {
    "synthesis": _synthesis,
    "errors": _errors,
    "healthy": _healthy,
    "replay": _replay,
    "sharpening": _sharpening,
}


def universal_losses(cfg: Any, pred: dict, batch: Any) -> dict[str, torch.Tensor]:
    block = getattr(cfg, "universal", None)
    out = {}
    for name, term in _TERMS.items():
        if (row := getattr(block, name, None)) is not None:
            out[f"loss_{name}"] = row.weight * term(cfg, row, pred, batch)
    return out


def term_keys(cfg: Any) -> frozenset[str]:
    """The ``training_metrics.csv`` columns of the terms ``cfg`` switches on."""
    block = getattr(cfg, "universal", None)
    names = [*cfg.parameters, *(n for n in _TERMS if getattr(block, n, None) is not None)]
    if getattr(cfg, "contrast_weight", 0.0):
        names.append("contrasts")
    if cfg.bloch_consistency_lambda > 0.0:
        names.append("bloch")
    return frozenset(f"loss_{name}" for name in names)
