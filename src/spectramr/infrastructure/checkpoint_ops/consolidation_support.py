"""Shared steps of the consolidation operations: scoring, released weights, ancestry, output state."""

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
from torch import nn

from spectramr.core.metrics.metric_directions import metric_higher_is_better
from spectramr.core.metrics.registry import get_metric
from spectramr.core.module_utils import strip_wrapper_prefixes
from spectramr.core.validation_fingerprint import input_fingerprint
from spectramr.data.precision import require_device_lift_route
from spectramr.infrastructure.checkpoint_ops.consolidation_reports import AveragingReport
from spectramr.infrastructure.checkpoint_ops.types import OperationContext
from spectramr.infrastructure.checkpointing.release import released_part
from spectramr.infrastructure.optimization.mode_connectivity import (
    BarrierResult,
    barrier_between_states,
)
from spectramr.infrastructure.optimization.norm_statistics import (
    NormStatReport,
    recompute_norm_statistics,
)

SCORED_BY = "inference_forward"  # the source arm's inference strategy ``forward_tensor``


class ForeignParentError(ValueError):
    """An ingredient descends from a different first-generation parent than the others."""


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def weights_checksum(state: Mapping[str, torch.Tensor]) -> str:
    return input_fingerprint(*(state[k] for k in sorted(state)))


def mode_of(metric: str) -> str:
    return "max" if metric_higher_is_better(metric) else "min"


def require_forward(ctx: OperationContext) -> Callable[[torch.Tensor], torch.Tensor]:
    """The context's scoring forward; an operation that needs one and has none raises."""
    if ctx.forward is None:
        raise RuntimeError("this context carries no forward; the runner provides one for needs_model operations")
    return ctx.forward


def score_candidate(
    model: nn.Module,
    loader: Iterable[Any],
    *,
    forward: Callable[[torch.Tensor], torch.Tensor],
    metric: str,
    device: str,
    num_batches: int | None,
) -> float:
    """Mean of ``metric`` over ``loader`` of ``forward(input)``; one host read at the end.

    ``forward`` is the inference strategy's ``forward_tensor`` on ``model``, which this puts in eval
    mode; the forward carries no ``no_grad``, so this runs it under one.
    A NaN score is returned, not raised: the caller decides whether that refuses a candidate.
    """
    require_device_lift_route("checkpoint consolidation scoring")
    fn = get_metric(metric)
    model.eval()
    total, count = torch.zeros((), device=device), 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if num_batches is not None and i >= num_batches:
                break
            if "input" not in batch or "target" not in batch:
                raise KeyError(
                    f"consolidation scores batches with 'input' and 'target'; got {sorted(batch)}"
                )
            pred = forward(batch["input"].to(device))
            total += torch.as_tensor(fn(pred, batch["target"].to(device)), device=device).float().mean()
            count += 1
    if count == 0:
        raise ValueError("the loader yielded no batch to score")
    return float(total / count)


def load_released(ctx: OperationContext, index: int) -> str:
    """Load the source's released part into the one model; the part's name."""
    source = ctx.sources[index]
    parts = ["generator", *(["ema"] if source.get("ema") else [])]
    part, _ = released_part(source["meta"], parts, use_ema_override=None)
    ctx.load_weights(index, part)
    return part


def released_snapshot(ctx: OperationContext, index: int) -> tuple[str, dict[str, torch.Tensor]]:
    """The source's released part, loaded into the one model and copied out."""
    part = load_released(ctx, index)
    return part, snapshot(ctx.model)


def exceeds(result: BarrierResult, cfg: Any) -> bool:
    """Whether the barrier is above ``cfg.barrier.max_relative``."""
    return result.relative > cfg.barrier.max_relative


def file_snapshot(ctx: OperationContext, path) -> dict[str, torch.Tensor]:
    """``models["generator"]`` of a file the runner reads, on the operation's device."""
    if ctx.read_state is None:
        raise RuntimeError("this context carries no read_state; the runner provides one")
    sd = strip_wrapper_prefixes(ctx.read_state(path)["models"]["generator"])
    return {k: v.to(ctx.device) for k, v in sd.items()}


def ancestry(state: Mapping[str, Any]) -> tuple[str, ...]:
    """The first-generation parent fingerprints; a source with no recorded parent is its own."""
    manifest = state["meta"]["manifest"]
    parents = (manifest.get("lifecycle") or {}).get("parents") or []
    if parents:
        return tuple(sorted(p["config_fingerprint"] for p in parents))
    own = (manifest.get("run") or {}).get("config_fingerprint")
    if own is None:
        raise ForeignParentError("a source records neither parents nor its own config fingerprint")
    return (own,)


def barrier_between(
    ctx: OperationContext,
    a: Mapping,
    b: Mapping,
    *,
    metric: str,
    grid: int,
    num_batches: int | None,
) -> BarrierResult:
    def evaluate(model: nn.Module) -> dict[str, float]:
        return {
            metric: score_candidate(
                model,
                ctx.loaders["val"],
                forward=require_forward(ctx),
                metric=metric,
                device=ctx.device,
                num_batches=num_batches,
            )
        }

    with torch.no_grad():
        return barrier_between_states(
            ctx.model,
            a,
            b,
            evaluate,
            metric=metric,
            mode=mode_of(metric),
            grid=grid,  # type: ignore[arg-type]
        )


def averaged_output(
    ctx: OperationContext,
    averaged: Mapping[str, torch.Tensor],
    *,
    source_index: int,
    metric: str,
    bn_batches: int,
    score_batches: int | None,
    ops: Mapping[str, Any],
    ingredients: tuple[str, ...],
    barrier: BarrierResult | None,
    **extra: Any,
) -> tuple[dict[str, Any], AveragingReport]:
    """Load ``averaged``, recompute norm statistics on ``train``, score on ``val``, build the state.

    The output keeps only ``models["generator"]`` and ``ops``: the source's EMA, optimiser and
    strategy parts describe a different weight set, and ``released_part`` is stamped ``generator``.
    """
    ctx.model.load_state_dict(averaged, strict=True)
    norm: NormStatReport = recompute_norm_statistics(
        ctx.model, ctx.loaders["train"], max_batches=bn_batches
    )
    score = score_candidate(
        ctx.model,
        ctx.loaders["val"],
        forward=require_forward(ctx),
        metric=metric,
        device=ctx.device,
        num_batches=score_batches,
    )
    if math.isnan(score):
        raise ValueError(f"the consolidated weights score NaN on {metric}")
    final = snapshot(ctx.model)
    source = ctx.sources[source_index]
    manifest = source["meta"]["manifest"]
    lifecycle = {**(manifest.get("lifecycle") or {}), "released_part": "generator"}
    state = {
        "meta": {**source["meta"], "manifest": {**manifest, "lifecycle": lifecycle}},
        "models": {"generator": final},
        "ops": dict(ops),
    }
    report = AveragingReport(
        ingredients=ingredients,
        barrier=barrier,
        norm_stats=norm,
        score=score,
        weight_checksum=weights_checksum(final),
        scored_by=SCORED_BY,
        **extra,
    )
    return state, report
