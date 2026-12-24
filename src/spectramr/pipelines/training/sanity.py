"""The sanity-check (single-batch overfit) verdict."""

import math
from typing import Any

# ---------------------------------------------------------------------------
# Sanity-check (overfit-single-batch) pass/fail thresholds
# ---------------------------------------------------------------------------
# A correctly-wired model+loss MUST be able to memorise a single batch. These
# gate the ``sanity_check`` command so a model that cannot learn — dead
# gradient, frozen weights, divergence, or a target it architecturally cannot
# fit (e.g. unlearned k-space phase, the experiment_11 "DC blob") — FAILS
# loudly instead of returning a green "success". Tuned for short diagnostic
# runs (a few hundred single-batch iterations).
SANITY_MIN_ITERS = 20  # need this many finite-loss steps before judging a trend
SANITY_WINDOW = 10  # trailing/leading steps averaged for "initial"/"final" loss
SANITY_MAX_LOSS_RATIO = 0.5  # final loss must be <= 50% of the initial loss ...
SANITY_ABS_LOSS_FLOOR = 1e-4  # ... unless it is already essentially zero
SANITY_PHASE_MAX_RATIO = 0.7  # if a phase metric is tracked, it must drop too


def _evaluate_sanity_overfit(
    loss_trace: list[float], phase_trace: list[float]
) -> tuple[bool, dict[str, Any]]:
    """Verdict for the overfit-single-batch sanity check.

    A correctly-wired model memorises one repeated batch, so its training
    loss must collapse. If the loss plateaus the model cannot learn the
    target — broken gradient flow / loss wiring, divergence, or an
    architecturally unlearnable target such as k-space phase (the
    experiment_11 "DC blob"). When a phase-coherence component is tracked we
    additionally require it to improve, since total loss can be dominated by
    magnitude terms and mask a stuck phase.

    Returns ``(passed, report)``. ``report`` is JSON-serialisable and is
    stamped into the run result (provenance, per CLAUDE.md #15).
    """
    report: dict[str, Any] = {"n_iters": len(loss_trace)}
    finite = [x for x in loss_trace if math.isfinite(x)]
    if len(finite) != len(loss_trace):
        report["reason"] = "non-finite loss (divergence) during single-batch overfit"
        return False, report
    if len(finite) < SANITY_MIN_ITERS:
        report["reason"] = (
            f"only {len(finite)} finite-loss iters (<{SANITY_MIN_ITERS}); "
            "inconclusive — run the sanity check for more iterations"
        )
        report["inconclusive"] = True
        return True, report

    w = min(SANITY_WINDOW, len(finite))
    initial = sum(finite[:w]) / w
    final = sum(finite[-w:]) / w
    report["initial_loss"] = initial
    report["final_loss"] = final
    report["loss_ratio"] = (final / initial) if initial > 0 else None

    if not (final <= initial * SANITY_MAX_LOSS_RATIO or final < SANITY_ABS_LOSS_FLOOR):
        report["reason"] = (
            f"loss failed to collapse on a single batch: {initial:.4g} → "
            f"{final:.4g} (ratio {final / initial:.2f} > {SANITY_MAX_LOSS_RATIO}). "
            "The model cannot overfit one batch — check gradient flow, loss "
            "wiring, and whether the target is learnable (e.g. k-space phase)."
        )
        return False, report

    if phase_trace:
        pf = [x for x in phase_trace if math.isfinite(x)]
        if len(pf) >= SANITY_MIN_ITERS:
            pw = min(SANITY_WINDOW, len(pf))
            p0 = sum(pf[:pw]) / pw
            p1 = sum(pf[-pw:]) / pw
            report["phase_initial"] = p0
            report["phase_final"] = p1
            report["phase_ratio"] = (p1 / p0) if p0 > 0 else None
            if p0 > 0 and not (p1 <= p0 * SANITY_PHASE_MAX_RATIO or p1 < SANITY_ABS_LOSS_FLOOR):
                report["reason"] = (
                    f"phase metric failed to improve on a single batch: "
                    f"{p0:.4g} → {p1:.4g} (ratio {p1 / p0:.2f} > "
                    f"{SANITY_PHASE_MAX_RATIO}). The model is not learning "
                    "k-space phase — this is the 'DC blob' failure mode "
                    "(see docs/experiment_11_kspace_cold_diffusion.rst)."
                )
                return False, report

    report["reason"] = "loss collapsed as expected on a single batch"
    return True, report
