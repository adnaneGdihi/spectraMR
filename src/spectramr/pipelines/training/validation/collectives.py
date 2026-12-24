"""Cross-rank reduction of validation metrics."""

import logging
from typing import Any

import torch

from spectramr.infrastructure.training.held_out_pass import (
    NO_PASS_COUNTS as HELD_OUT_NO_PASS_COUNTS,
)

logger = logging.getLogger(__name__)


def _all_reduce_val_metrics(val_accum, val_finite, val_seen, val_weight, device):
    """Sum per-rank validation sums, per-key weights and sample counts across DDP ranks.

    Under DDP the validation loader is sharded by ``ShardedEvalSampler`` (no
    padding), so each rank's sums cover only its share, and the shares may differ
    in size.
    Summing sums and weights across ranks before dividing yields the
    sample-weighted global mean.

    Every rank must issue the same collectives with the same vector length, or
    the job hangs (#1323): a rank whose batches all raised holds no keys at all.
    The ranks therefore first agree on the union of keys, then reduce
    ``[sums..., finite weights..., seen weights..., sample count]`` as one
    vector, with zeros for keys a rank never produced.

    No-op (returns the inputs unchanged) when ``torch.distributed`` is not
    initialised, i.e. on every single-process ``spectramr train`` run.

    Args:
        val_accum: ``{metric_name: running_sum}`` where each sum is a float or
            tensor, already weighted by its batch's sample count, non-finite
            values excluded.
        val_finite: ``{metric_name: finite_weight}``, the samples behind each sum.
        val_seen: ``{metric_name: seen_weight}``, the samples that emitted the
            key, finite or not. A key missing from either map reduces as 0.
        val_weight: Validation **samples** on this rank (issue #1347).
        device: Device for the all-reduce tensor (the model/pipeline device).

    Returns:
        ``(accum, finite, seen, weight)``, reduced. Under DDP an array-valued
        sum is pooled over its elements, so its mean is the sample- and
        element-pooled mean.
    """
    import torch.distributed as dist

    from spectramr.core.parallel_groups import dp_group, dp_world_size

    if not (dist.is_available() and dist.is_initialized()):
        return val_accum, val_finite, val_seen, val_weight

    # Reduce over the data-parallel group only: model-parallel peers hold the same
    # samples, so a world-wide sum would count each sample once per peer.
    group = dp_group()
    gathered: list[Any] = [None] * dp_world_size()
    dist.all_gather_object(gathered, sorted(val_accum), group=group)
    keys = sorted({k for rank_keys in gathered for k in (rank_keys or ())})

    def _scalar(v) -> torch.Tensor:
        if isinstance(v, torch.Tensor):
            v = v.detach().to(device=device, dtype=torch.float64)
            return v.reshape(()) if v.numel() == 1 else v.mean()
        return torch.tensor(float(v), dtype=torch.float64, device=device)

    entries = [
        _scalar(part.get(k, 0.0)) for part in (val_accum, val_finite, val_seen) for k in keys
    ]
    entries.append(_scalar(float(val_weight)))
    reduced = torch.stack(entries)
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=group)
    values = reduced.tolist()
    n = len(keys)

    def _segment(i):
        return {k: values[i * n + j] for j, k in enumerate(keys)}

    return _segment(0), _segment(1), _segment(2), round(values[-1])


def reduce_validation_pass(
    vp,
    pipeline,
    logging_service,
    tb_writer,
    val_accum,
    val_finite,
    val_seen,
    val_count,
    val_samples,
    val_unweighted_batches,
    _val_warn_count,
    _first_val_failure,
):
    _mem_trace = vp._mem_trace
    batch_rows = vp.batch_rows
    _held_out = vp._held_out
    _embeds = vp._embeds

    _mem_trace.end()

    if val_unweighted_batches:
        logger.warning(
            "[VAL] %d of %d validation batch(es) carried no tensor with a batch "
            "axis, so their metrics were weighted as a single sample each. The "
            "epoch mean is sample-weighted for the rest; treat the value as "
            "mixed-weighting until the strategy's validation_step returns a "
            "batch this loop can size.",
            val_unweighted_batches,
            val_count,
        )

    if batch_rows is not None:
        # Raises on a write failure for the same reason the validation CSV does:
        # a run that promised per-slice rows and silently has none is worse than
        # one that stops here.
        _written = batch_rows.flush()
        if logging_service:
            logging_service.log_info(f"[VAL ROWS] Saved {_written} batch rows → {batch_rows.path}")
    # Under DDP each rank validated only its share of the val set;
    # sum across ranks so the means below cover the FULL validation set. Every
    # rank reaches these collectives, including one whose batches all raised,
    # because a rank that left early would hang its peers (#1323).
    val_accum, val_finite, val_seen, val_samples = _all_reduce_val_metrics(
        val_accum, val_finite, val_seen, val_samples, getattr(pipeline, "device", None)
    )
    # A batch that raised is excluded from every mean below, so a deterministic
    # per-batch refusal biases the metrics toward the batches that passed. The
    # count is a column, present at 0, so an unbiased row is distinguishable.
    batch_counts, _, _, _ = _all_reduce_val_metrics(
        {
            "failed": float(_val_warn_count),
            "succeeded": float(val_count),
            **(_held_out.counts() if _held_out is not None else HELD_OUT_NO_PASS_COUNTS),
        },
        {},
        {},
        0,
        getattr(pipeline, "device", None),
    )
    # Main rank only, after every collective: a write here cannot strand peers in a reduce.
    if _embeds is not None:
        _embeds.finish(tb_writer)

    # Any batch that raised fails the run (F36), judged on the global counts so
    # every rank raises together.
    if batch_counts["failed"] > 0:
        failed, attempted = (
            round(batch_counts["failed"]),
            round(batch_counts["failed"] + batch_counts["succeeded"]),
        )
        lead = (
            f"Validation produced zero successful batches: all {failed} validation batch(es) "
            "raised an exception."
            if batch_counts["succeeded"] == 0
            else f"Validation lost {failed} of {attempted} batch(es) to an exception."
        )
        # A batch that raised is excluded from every metric, so a deterministic per-slice refusal
        # biases the selection metric toward the slices that passed and moves it differently per arm.
        raise RuntimeError(
            f"{lead} A run cannot be considered passing when validation did not cover its set: "
            "track the failure down and fix the validation forward path (shape or channel "
            "mismatch, a refused sampler argument, OOM) rather than letting the run select a "
            "checkpoint on the batches that survived (CLAUDE.md #10).\n"
            "--- first validation-batch failure (root cause) ---\n"
            f"{_first_val_failure.rstrip() or '(traceback unavailable)'}"
        )
    # An inert held-out operator is judged on the global tally, so every rank raises together
    # and one degenerate batch (a background slice) cannot fail the pass.
    if _held_out is not None:
        _held_out.refuse_inert(batch_counts)
    return val_accum, val_finite, val_seen, val_samples, batch_counts
