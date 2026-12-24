"""Sample-weighted aggregation of per-batch validation metrics and the monitor-coverage check."""

import logging
import math

import torch

from spectramr.core.metrics.outcome import NotApplicableSample
from spectramr.core.metrics.pooled_ratio import is_pooled, pool_ratio_columns
from spectramr.core.metrics.reciprocal import is_reciprocal
from spectramr.core.metrics.sample_scores import KnownSampleMean
from spectramr.data.batch_types import TrainingBatch
from spectramr.infrastructure.services.metric_keys import early_stop_monitor_candidates

logger = logging.getLogger(__name__)


def _validation_batch_sample_count(val_batch, val_input, val_target):
    """How many samples a validation batch contributed, or ``None``.

    The epoch metric is a **sample-weighted** mean (issue #1347), so every batch
    needs a weight. Read it off whichever reference tensor is available -- the
    target first, because that is the tensor every full-reference metric graded
    against -- and fall back through the batch container.

    Args:
        val_batch: The loader's batch, already adapted to a ``TrainingBatch``
            where possible.
        val_input: The unpacked input tensor, or ``None``.
        val_target: The unpacked target tensor, or ``None``.

    Returns:
        The leading-axis length, or ``None`` when no tensor with a batch axis
        could be found. ``None`` is a *reported* outcome, never silently coerced
        -- see the caller, which counts these and warns once.
    """
    candidates = [val_target, val_input]
    if isinstance(val_batch, TrainingBatch):
        candidates += [val_batch.target, val_batch.input]
    elif isinstance(val_batch, dict):
        candidates += [val_batch.get("target"), val_batch.get("input")]
    for candidate in candidates:
        if isinstance(candidate, torch.Tensor) and candidate.ndim >= 1:
            return int(candidate.shape[0])
    return None


_POS_INF_SUFFIX = "::pos_inf"


def _pos_inf_key(key: str) -> str:
    return key + _POS_INF_SUFFIX


_NOT_APPLICABLE_SUFFIX = "::not_applicable"
#: Items a column was scored on beyond the batch's sample count: the slices of folded volumes.
_FOLDED_ITEMS_SUFFIX = "::folded_items"
_COUNTER_SUFFIXES = (_POS_INF_SUFFIX, _NOT_APPLICABLE_SUFFIX, _FOLDED_ITEMS_SUFFIX)


def _not_applicable_key(key: str) -> str:
    return key + _NOT_APPLICABLE_SUFFIX


def _not_applicable_count(val_accum, key: str) -> float:
    """Samples of ``key`` the metric declared not applicable (kept in ``val_accum``, reduced with it)."""
    return _counter(val_accum, _not_applicable_key(key))


def _folded_item_count(val_accum, key: str) -> float:
    """Items of ``key`` beyond the pass's sample count (see :data:`_FOLDED_ITEMS_SUFFIX`)."""
    return _counter(val_accum, key + _FOLDED_ITEMS_SUFFIX)


def _counter(val_accum, counter_key: str) -> float:
    n = val_accum.get(counter_key, 0.0)
    return float(n.max().item()) if isinstance(n, torch.Tensor) else float(n)


def _accumulate_finite_metrics(val_accum, val_finite, val_seen, metrics, batch_n):
    """Add one batch's metrics to the per-key running sums, skipping non-finite values.

    Each key keeps its own finite weight, so one NaN slice drops out of that
    column's mean instead of turning the whole column NaN for the pass (#2545).
    ``val_seen`` counts the samples that emitted the key at all, so a key absent
    from a batch is not reported as skipped. Tensor metrics stay on device
    (``torch.where``, no Python test of a device value): a per-batch host sync is
    what non-negotiable 9 forbids. ``+inf`` samples are also counted under
    ``_pos_inf_key(k)`` in ``val_accum``, so the selection column can read a
    failed guard (``selection_rules._composite``) as ``+inf`` at pass end. A declared
    ``NotApplicableSample`` is neither finite nor seen: it only adds to
    ``_not_applicable_key(k)``, so the column's coverage and skip counts leave it out. A
    ``KnownSampleMean`` weighs only the items behind it; the others count as non-finite, and
    items beyond ``batch_n`` (a volume's slices) are counted under ``_FOLDED_ITEMS_SUFFIX``.
    """
    for k, v in metrics.items():
        if isinstance(v, NotApplicableSample):
            val_accum.setdefault(k, 0.0)
            val_finite.setdefault(k, 0.0)
            na_key = _not_applicable_key(k)
            val_accum[na_key] = val_accum.get(na_key, 0.0) + float(batch_n)
            continue
        n_items = float(batch_n)
        # A ratio metric is averaged on its unbiased, reciprocal scale (PAPER 5.3):
        # a pass mean of per-slice N_eq is dominated by the low-signal slices whose
        # corrected MSE is near zero. One owner of which metrics: core.metrics.reciprocal.RECIPROCAL.
        if is_reciprocal(k):
            v = torch.reciprocal(v.detach()) if isinstance(v, torch.Tensor) else _reciprocal(v)
        pos_inf_key = _pos_inf_key(k)
        if isinstance(v, torch.Tensor):
            v = v.detach()
            if not is_reciprocal(k):
                val_accum[pos_inf_key] = val_accum.get(pos_inf_key, 0.0) + (
                    torch.isposinf(v).to(torch.float32) * batch_n
                )
            ok = torch.isfinite(v)
            weighted = torch.where(ok, v * batch_n, torch.zeros_like(v))
            weight = ok.to(torch.float32) * batch_n
        else:
            fv = float(v)
            ok = math.isfinite(fv)
            if isinstance(v, KnownSampleMean):
                n_items, n_known = float(v.samples.numel()), v.known
                folded_key = k + _FOLDED_ITEMS_SUFFIX
                val_accum[folded_key] = val_accum.get(folded_key, 0.0) + n_items - batch_n
            else:
                n_known = n_items
            weight = float(n_known) if ok else 0.0
            weighted = fv * weight if ok else 0.0
            if fv == math.inf and not is_reciprocal(k):
                val_accum[pos_inf_key] = val_accum.get(pos_inf_key, 0.0) + float(batch_n)
        val_accum[k] = val_accum.get(k, 0.0) + weighted
        val_finite[k] = val_finite.get(k, 0.0) + weight
        val_seen[k] = val_seen.get(k, 0.0) + n_items


def _apply_monitor_coverage(
    avg_metrics,
    monitor_key,
    val_finite,
    val_seen,
    val_samples,
    *,
    n_not_applicable=0.0,
    n_folded_items=0.0,
) -> None:
    """Stamp the share of applicable samples with a finite selection value; < 1 is not selectable.

    Coverage counts finite samples over the samples the column applies to, so one NaN slice, or
    a batch that did not emit the monitor (a cascade mean that went ``_partial`` on it), makes
    the pass read ``nan`` instead of ranking it on a subset of what every other pass and arm is
    ranked on. A sample the metric declared not applicable (``NotApplicableSample``) is in
    neither count, and a pass where every sample is one has nothing to rank. A column scored per
    slice of a folded volume counts its slices (``n_folded_items`` more than samples). A ``+inf``
    already stamped by ``_apply_monitor_pos_inf`` is kept: both are unselectable. A pooled-ratio column
    is read from pooled sums, and a batch with no eligible slice (an all-FLAIR batch) carries a
    NaN placeholder beside zero sums: its coverage counts the samples that emitted it, and
    ``pool_ratio_columns`` already reads NaN when the pooled value itself is undefined.
    """
    counted = val_seen if is_pooled(monitor_key) else val_finite
    n_finite = _finite_count(counted.get(monitor_key, 0.0))
    n_na = float(n_not_applicable)
    applicable = val_samples + float(n_folded_items) - n_na
    coverage = n_finite / applicable if val_samples and applicable > 0 else 0.0
    avg_metrics["val_monitor_coverage"] = float(coverage)
    # Stamped on every pass: a row's columns must not depend on the data it scored.
    avg_metrics["val_monitor_samples_not_applicable"] = n_na
    if n_na > 0 and val_samples and applicable <= 0:
        logger.warning(
            "[VAL] the selection column '%s' was not applicable to any of the %d validation "
            "samples (declared exclusions, e.g. no anatomy under the coil maps), so there is "
            "nothing to rank. This pass is not selectable (the column reads nan).",
            monitor_key,
            val_samples,
        )
    elif coverage < 1.0:
        logger.warning(
            "[VAL] the selection column '%s' was finite in %.0f of %d applicable validation "
            "samples (%d emitted it, %.0f of those non-finite; %.0f declared not applicable). "
            "This pass is not selectable (the column reads nan).",
            monitor_key,
            n_finite,
            round(applicable),
            round(val_seen.get(monitor_key, 0.0)),
            max(0.0, val_seen.get(monitor_key, 0.0) - n_finite),
            n_na,
        )
    if coverage < 1.0 and avg_metrics.get(monitor_key) != math.inf:
        avg_metrics[monitor_key] = float("nan")


def _apply_monitor_pos_inf(avg_metrics, monitor_key, val_accum) -> None:
    """A selection column that took ``+inf`` from any sample reads ``+inf`` for the pass.

    The column's mean drops non-finite samples, so without this a pass whose guard failed
    on all but one batch would be ranked on that one batch. NaN is left to the coverage rule.
    """
    n = val_accum.get(_pos_inf_key(monitor_key), 0.0)
    n = float(n.max().item()) if isinstance(n, torch.Tensor) else float(n)
    if n > 0:
        logger.warning(
            "[VAL] the selection column '%s' received +inf from %d validation samples "
            "(a failed selection guard); this pass is not selectable (the column reads +inf).",
            monitor_key,
            round(n),
        )
        avg_metrics[monitor_key] = math.inf


def _reciprocal(value) -> float:
    fv = float(value)
    return math.inf if fv == 0.0 else 1.0 / fv


def _pass_mean(key: str, v_sum, n_finite) -> float:
    """One column's pass value: the finite mean, back on the metric's own scale.

    A reciprocal metric was accumulated as ``1/value`` (``_accumulate_finite_metrics``),
    so its pass value is ``1 / mean(1/value)``.
    """
    mean = _finite_mean(v_sum, n_finite)
    return _reciprocal(mean) if is_reciprocal(key) else mean


def _pass_values(val_accum, val_finite, val_seen) -> tuple[dict[str, float], dict[str, int]]:
    """``(pass value per column, skipped samples per column)`` from the pass's running sums."""
    avg_metrics: dict[str, float] = {}
    skipped: dict[str, int] = {}
    for k, v_sum in val_accum.items():
        if k.endswith(_COUNTER_SUFFIXES):
            continue
        n_finite = val_finite.get(k, 0.0)
        avg_metrics[k] = _pass_mean(k, v_sum, n_finite)
        skipped[k] = _skipped_samples(n_finite, val_seen.get(k, 0.0))
    # A ratio metric's pass value is its pooled numerator over its pooled denominator.
    pool_ratio_columns(avg_metrics)
    return avg_metrics, skipped


def _finite_mean(v_sum, n_finite) -> float:
    """Per-key mean over the samples that were finite; NaN when none were.

    An array-valued metric is averaged element-wise first and then over its
    elements, as before the per-key weights existed.
    """
    if isinstance(v_sum, torch.Tensor) or isinstance(n_finite, torch.Tensor):
        v_sum = torch.as_tensor(v_sum, dtype=torch.float64)
        n_finite = torch.as_tensor(n_finite, dtype=torch.float64, device=v_sum.device)
        mean = torch.where(
            n_finite > 0, v_sum / n_finite.clamp_min(1e-12), torch.full_like(v_sum, math.nan)
        )
        return float(mean.mean().item())
    return float(v_sum) / float(n_finite) if n_finite > 0 else math.nan


def _finite_count(n_finite) -> float:
    """Finite samples of a column; for an array metric, its worst element."""
    if isinstance(n_finite, torch.Tensor):
        return float(n_finite.detach().min().item()) if n_finite.numel() else 0.0
    return float(n_finite)


def _skipped_samples(n_finite, n_seen) -> int:
    """Samples that emitted a key but were non-finite; for an array metric, its worst element."""
    return max(0, round(float(n_seen) - _finite_count(n_finite)))


def _resolve_val_monitor(pipeline, keys) -> tuple[str | None, str | None]:
    """The configured early-stopping metric and the validation key it resolves to.

    Uses the same alias candidates as the training loop, so the guard below
    reads the column that selection will read.
    """
    es = getattr(getattr(pipeline, "config", None), "early_stopping", None)
    if es is None or not getattr(es, "enabled", False):
        return None, None
    monitor = getattr(es, "metric", None)
    if not isinstance(monitor, str) or not monitor:
        return None, None
    for cand in early_stop_monitor_candidates(monitor):
        if cand in keys:
            return monitor, cand
    return monitor, None
