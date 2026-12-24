"""Range collection and the Q1 refusals (SPEC-LIFECYCLE-001 Q1).

Cost class: ``collect_ranges`` runs two forward passes over the ``batches`` calibration batches
(amax, then histogram), on-device ``torch.bincount`` per ruled layer, with ONE host read after the
loop; ``torch.bincount`` syncs on CUDA, acceptable for a once-per-run calibration.
"""

from collections.abc import Iterable, Mapping, Sequence
from itertools import islice
from typing import Any, Literal

import torch
from torch import nn

from spectramr.models.quantization.types import (
    HIST_BINS,
    ActivationCalibrator,
    LayerQuantRule,
    NormalizationContractError,
    RangeRow,
    RangeTable,
)

QMAX = 127
_MIN_SCALE = 1e-8


def _model_input(batch: Any) -> torch.Tensor:
    """The prepared model input of one calibration batch: a tensor or ``batch["input_prepared"]``."""
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, Mapping) and isinstance(batch.get("input_prepared"), torch.Tensor):
        return batch["input_prepared"]
    raise TypeError(
        "calibration batches must be a tensor or a mapping with a tensor 'input_prepared'; "
        f"got {type(batch).__name__}"
    )


def collect_ranges(
    model: nn.Module,
    loader: Iterable[Any],
    rules: Mapping[str, LayerQuantRule],
    batches: int,
    *,
    calibrator: ActivationCalibrator = "max",
    percentile: float = 99.99,
) -> RangeTable:
    """Histogram (2048 bins), amax, scale and clipped fraction of each ruled layer's input.

    SPEC-LIFECYCLE-001 Q1. Under ``torch.no_grad``; exactly ``batches`` batches are consumed.
    """
    if calibrator not in ("max", "percentile"):
        raise ValueError(f"unknown activation calibrator {calibrator!r}; use 'max' or 'percentile'")
    if not 0.0 < percentile <= 100.0:
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    if batches < 1:
        raise ValueError(f"batches must be >= 1, got {batches}")
    inputs = [_model_input(b) for b in islice(iter(loader), batches)]
    if len(inputs) < batches:
        raise ValueError(f"loader yielded {len(inputs)} batches, {batches} requested")
    names = list(rules)
    amax = {n: torch.zeros((), device=inputs[0].device) for n in names}
    hist = {n: torch.zeros(HIST_BINS, device=inputs[0].device) for n in names}
    state = {"pass": 0}

    def make(name: str):
        def fn(_module: nn.Module, args: tuple) -> None:
            a = args[0].detach().abs().float()
            if state["pass"] == 0:
                amax[name] = torch.maximum(amax[name], a.amax())
            else:
                top = amax[name].clamp_min(_MIN_SCALE)
                idx = (a / top * HIST_BINS).clamp_(max=HIST_BINS - 1).long().flatten()
                hist[name] += torch.bincount(idx, minlength=HIST_BINS).float()
        return fn

    handles = [model.get_submodule(n).register_forward_pre_hook(make(n)) for n in names]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for state["pass"] in (0, 1):  # amax first, then the histogram over [0, amax]
                for x in inputs:
                    model(x)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    h_all = torch.stack([hist[n] for n in names])  # (L, bins)
    cum = h_all.cumsum(dim=1) / h_all.sum(dim=1, keepdim=True).clamp_min(1.0)
    amax_all = torch.stack([amax[n] for n in names])
    q = 1.0 if calibrator == "max" else percentile / 100.0
    last = (cum < q - 1e-12).sum(dim=1).clamp_(max=HIST_BINS - 1)  # first bin reaching q
    clip_val, clipped = amax_all, torch.zeros_like(amax_all)
    if calibrator == "percentile":
        clip_val = amax_all * (last + 1).float() / HIST_BINS
        clipped = 1.0 - cum.gather(1, last[:, None])[:, 0]
    packed = torch.cat(
        [amax_all[:, None], clip_val[:, None], clipped[:, None], h_all], dim=1
    ).double().cpu().tolist()  # the one host read
    pct = 100.0 if calibrator == "max" else percentile
    rows = {
        n: RangeRow(
            amax=r[0], scale=max(r[1], _MIN_SCALE) / QMAX, percentile=pct,
            clipped_fraction=min(max(r[2], 0.0), 1.0),
            histogram=tuple(int(v) for v in r[3:]), bin_edges=(0.0, r[0]),
        )
        for n, r in zip(names, packed, strict=True)
    }  # fmt: skip
    return RangeTable(calibrator=calibrator, batches_used=batches, rows=rows)


def require_normalized_input(
    normalization: Mapping[str, Any] | None, *, input_domain: Literal["kspace", "image"]
) -> None:
    """Raise ``NormalizationContractError`` when INT8 would see raw k-space.

    SPEC-LIFECYCLE-001 Q1. Reads ``manifest.data.normalization`` (``asdict(KSpaceNormalizationSpec)``).
    An absent or ``enabled=False`` record is refused for k-space and for image-domain input alike
    (user decision: experiment_96 as written is refused). Host-side, once per run.
    """
    if input_domain not in ("kspace", "image"):
        raise ValueError(f"input_domain must be 'kspace' or 'image', got {input_domain!r}")
    enabled = bool(normalization and normalization.get("enabled"))
    if enabled:
        return
    state = "absent" if not normalization else "enabled=False"
    raise NormalizationContractError(
        "INT8 quantizes the I1 normalized representation"
        + (", never raw k-space" if input_domain == "kspace" else "")
        + f"; manifest.data.normalization is {state} (input_domain={input_domain}). Enable "
        "data normalization (as an experiment_96-style config must) or opt out of compression."
    )


def check_quant_ranges_recorded(
    table: RangeTable,
    *,
    quantized_layers: Sequence[str],
    physics_layers: Sequence[str],
    first_layer: str,
    amax_bound: float,
) -> list[str]:
    """Failure messages (empty = pass): a quantized layer without a row, a row for a physics
    module, or the first layer's amax above ``amax_bound`` (raw k-space).

    SPEC-LIFECYCLE-001 Q1; the body of the ``quant_ranges_recorded`` witness. Host-side.
    """
    out = [f"quantized layer {n!r} has no range row" for n in quantized_layers if n not in table.rows]
    out += [f"range row for physics module {n!r}" for n in physics_layers if n in table.rows]
    first = table.rows.get(first_layer)
    if first is not None and first.amax > amax_bound:
        out.append(
            f"first layer {first_layer!r} amax {first.amax:g} exceeds {amax_bound:g}: raw k-space?"
        )
    return out
