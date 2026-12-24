"""Cascade-mean stamping helpers of DiffusionTrainingStrategy."""

from collections.abc import Iterable

from spectramr.core.metrics.outcome import NotApplicableSample


def _all_not_applicable(values: list[object]) -> NotApplicableSample | None:
    """The first rung's marker when every value is a ``NotApplicableSample``, else ``None``."""
    if values and all(isinstance(v, NotApplicableSample) for v in values):
        return values[0]
    return None


def _stamp_accel_psnr_gap(all_metrics: dict[str, float], cascading_levels: list[int]) -> None:
    """Stamp the across-acceleration PSNR gap — the DC-blob signal.

    Soft-DC carries the LOW-acceleration PSNR by injecting measured k-space,
    so a healthy-looking ``val_psnr_2x`` can coexist with a blobby HIGH-R
    output: the gap between the least- and most-accelerated buckets is
    exactly what the model itself (not DC) must close. A *shrinking* gap as
    training proceeds is the signal that the pre-DC fidelity supervision is
    working. Stamping it makes the blob signal a first-class, monitorable
    column rather than something inferred by eye from per-R columns.

    For ``psnr`` and ``robust_mri_psnr`` it stamps
    ``val_<metric>_accel_gap = val_<metric>_<lo>x - val_<metric>_<hi>x``
    (lo = least accelerated, hi = most accelerated). No-op for a metric with
    fewer than the two endpoint levels present, or with < 2 levels.

    Args:
        all_metrics: The per-level metric dict (mutated in place).
        cascading_levels: Acceleration levels evaluated this validation.
    """
    if not cascading_levels or len(cascading_levels) < 2:
        # ...and say so. This branch was unreachable while the ladder was a
        # 3-element module constant; `validation.cascade.levels: [8]` makes
        # it live, and returning silently would leave BOTH the gap column
        # and the flag below absent -- reintroducing exactly the
        # indistinguishable-absence the flag was added (#1303) to remove.
        # A one-rung ladder has no gap by construction, which is a fact
        # worth recording, not a reason to record nothing.
        all_metrics["val_accel_gap_unavailable"] = 1.0
        return
    lo, hi = min(cascading_levels), max(cascading_levels)
    stamped = False
    for metric in ("psnr", "robust_mri_psnr"):
        k_lo, k_hi = f"val_{metric}_{lo}x", f"val_{metric}_{hi}x"
        if k_lo in all_metrics and k_hi in all_metrics:
            all_metrics[f"val_{metric}_accel_gap"] = float(all_metrics[k_lo]) - float(
                all_metrics[k_hi]
            )
            stamped = True
    # An absent gap column used to be indistinguishable from a gap that was
    # never asked for. Record the no-op so "the DC-blob signal is missing"
    # is DATA rather than something a reader has to infer from an absence
    # (#1303, pitfall #16).
    all_metrics["val_accel_gap_unavailable"] = 0.0 if stamped else 1.0


def _configured_validation_metrics(self) -> list[str]:
    """Base names declared in ``validation.metrics``, as the cascade-mean set.

    ``config.validation`` is ``ValidationConfigSchema | None`` on the frozen
    SSOT and ``metrics`` is a declared field, so both are read directly: the
    old ``getattr(self.config, "validation", None)`` default could never fire
    and only hid the contract (non-negotiable #1). ``metrics`` may be a list,
    a ``{name: enabled}`` mapping, or None, and entries may be enums.
    """
    validation = self.config.validation
    raw = validation.scoring.compute if validation is not None else None
    if isinstance(raw, dict):
        raw = [name for name, enabled in raw.items() if enabled]
    names: list[str] = []
    for entry in raw or ():
        name = getattr(entry, "value", entry)
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _stamp_accel_mean(
    all_metrics: dict[str, float],
    cascading_levels: list[int],
    metric_names: Iterable[str] | None = None,
    *,
    complete: bool = True,
) -> None:
    """Stamp the cascade-mean — the non-pathological checkpoint-selection target.

    Selecting on a single acceleration is unsafe in either direction:
    ``val_<metric>_2x`` (the easiest) lets a run "win" while collapsing at
    high R (a DC blob scores well at 2x), while ``val_<metric>_8x`` alone is
    *monotone-degrading* under the experiment_11 negative-transfer collapse,
    so ``restore_best_weights`` provably keeps the earliest (high-t-untrained)
    checkpoint — the exact 2026-06-06 self-defeating-fix failure.

    The mean over the in-distribution cascade (least→most accelerated) is the
    honest target: it rises only when the WHOLE cascade improves, cannot be
    gamed by collapsing high R, and is not self-defeating. Point
    ``metrics.best_metric_name`` / ``early_stopping.metric`` at
    ``val_robust_mri_psnr_mean``.

    Stamps ``val_<metric>_mean`` over the in-distribution ``_<R>x`` columns
    present, for every metric in ``metric_names``. No-op with < 1 level present.

    ``metric_names`` was a hardcoded ``("psnr", "robust_mri_psnr")``, so a metric
    added to ``validation.metrics`` got its per-level ``val_<m>_<R>x`` columns but
    never a ``_mean`` — and pointing ``best_metric_name`` at one selected on a key
    the run never computes (pitfall #18). ``psnr``/``robust_mri_psnr`` stay in the
    set unconditionally so every arm selecting on them is unaffected.

    Args:
        all_metrics: The per-level metric dict (mutated in place).
        cascading_levels: Acceleration levels evaluated this validation.
        metric_names: Metric base names to average. ``None`` keeps the two
            defaults, preserving the pre-2026-07-29 behaviour for callers that
            do not pass the configured validation metrics.
        complete: Whether every in-distribution level was evaluated. When
            False the average is stamped as ``val_<metric>_mean_partial``
            instead of ``val_<metric>_mean`` (#1303) — see below.

    Why an incomplete cascade may not use the ``_mean`` name:
        The mean was previously taken over *whichever levels survived*, under
        the column name a complete cascade uses. Because the ladder is
        monotone in difficulty, losing the hardest rung RAISES the number: a
        run that failed at 32x outscored one that evaluated all three, and
        ``restore_best_weights`` would prefer the broken one. Two
        incomparable quantities cannot share a column name, so the partial
        one is published under its own — an arm selecting on ``_mean`` then
        finds the key missing (loud) rather than a flattering wrong value
        (silent). Nothing in ``experiments/inprogress/`` is affected today:
        all 63 step-scheduled arms declare a ladder covering every level.
    """
    if not cascading_levels:
        return
    names = {"psnr", "robust_mri_psnr"}
    names.update(metric_names or ())
    for metric in sorted(names):
        raw = [
            all_metrics[f"val_{metric}_{accel}x"]
            for accel in cascading_levels
            if f"val_{metric}_{accel}x" in all_metrics
        ]
        vals = [float(v) for v in raw]
        # A rung without this metric makes its mean partial, as a skipped rung does.
        full = complete and len(vals) == len(cascading_levels)
        if vals:
            # A NaN rung makes the mean NaN; only a column not applicable on every rung stays so.
            marked = _all_not_applicable(raw)
            all_metrics[f"val_{metric}{'_mean' if full else '_mean_partial'}"] = (
                marked if marked is not None else sum(vals) / len(vals)
            )


def _stamp_zf_normalised_mean(
    all_metrics: dict[str, float],
    cascading_levels: list[int],
    *,
    complete: bool = True,
    metric: str = "hfen",
) -> None:
    """Stamp ``val_<metric>_vs_zf_mean``: the cascade mean of model / zero-filled, per rung.

    HFEN of the model grows with the rung, so an unweighted mean of ``val_hfen_<R>x`` is
    dominated by 32x, where nothing is recoverable, and rewards the least committal output
    there. Dividing each rung by the zero-filled baseline's HFEN on the same rung puts the rungs
    on one axis (below 1 beats zero-filling). A rung whose baseline is missing or not positive
    cannot be normalised and makes the mean ``_partial``, as a skipped rung does (#1303).
    """
    ratios: list[float] = []
    for accel in cascading_levels:
        model = all_metrics.get(f"val_{metric}_{accel}x")
        zero_filled = all_metrics.get(f"val_zf_{metric}_{accel}x")
        if model is None or zero_filled is None or not float(zero_filled) > 0.0:
            complete = False
            continue
        ratios.append(
            model if isinstance(model, NotApplicableSample) else float(model) / float(zero_filled)
        )
    if ratios:
        suffix = "_mean" if complete else "_mean_partial"
        marked = _all_not_applicable(ratios)
        all_metrics[f"val_{metric}_vs_zf{suffix}"] = (
            marked if marked is not None else sum(ratios) / len(ratios)
        )
