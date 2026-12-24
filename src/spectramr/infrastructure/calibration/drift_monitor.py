"""Label-free calibration drift monitor and per-group coverage (SPEC-LIFECYCLE-001 U10, U4).

Host-side once per campaign over the time-ordered ``ood_gate_decisions.json`` rows.
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from spectramr.config.schemas.ood_gate import GateDecision
from spectramr.core.metrics.dkw import dkw_slack
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.ood_gate import MARGINAL


@dataclass(frozen=True)
class DriftAlarm:
    """A window whose reject rate is above what the calibration set allows."""

    window_index: int
    first_case: str
    n: int
    rejects: int
    lower_bound: float
    threshold: float


@dataclass(frozen=True)
class DriftReport:
    """Alarms plus the rows that were not scored, so skipped volumes stay visible."""

    alarms: list[DriftAlarm]
    num_windows: int
    num_unseen_group: int


class DriftMonitor:
    """Non-overlapping windows over time-ordered in-distribution decisions.

    A window alarms when its Clopper-Pearson lower bound at ``delta / W`` (Bonferroni over W windows)
    exceeds ``k/(n+1) + dkw_slack(n, delta)``; ``n`` is the calibration size, ``k = floor(alpha (n+1))``.
    A trailing partial window is not scored, and ``unseen_group`` rows (no p-value) are skipped.
    After an alarm the gate's guarantee is void and a refit is needed.
    """

    def __init__(self, window: int, delta: float) -> None:
        if isinstance(window, bool) or not isinstance(window, int) or window < 20:
            raise ConfigurationError(f"drift window must be an int >= 20; got {window!r}.")
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not 0.0 < delta < 0.5:
            raise ConfigurationError(f"drift delta must lie in (0, 0.5); got {delta!r}.")
        self.window, self.delta = window, float(delta)

    def scan(self, decisions: Sequence[GateDecision]) -> list[DriftAlarm]:
        """Alarms for ``decisions`` in time order."""
        return self.scan_report(decisions).alarms

    def scan_report(self, decisions: Sequence[GateDecision]) -> DriftReport:
        """Alarms, window count and the number of ``unseen_group`` rows that were skipped."""
        rows = [d for d in decisions if d.verdict != "unseen_group"]
        num_unseen = len(decisions) - len(rows)
        windows = len(rows) // self.window
        if windows == 0:
            return DriftReport([], 0, num_unseen)
        rows = rows[: windows * self.window]
        if len({d.alpha for d in rows}) != 1:
            raise ConfigurationError("decisions mix several alpha values; scan one gate's rows.")
        alpha = rows[0].alpha
        reject = torch.tensor([d.verdict == "reject" for d in rows]).reshape(windows, self.window)
        n_cal = torch.tensor([d.n_group for d in rows]).reshape(windows, self.window).amin(dim=1)
        counts, sizes = reject.sum(dim=1).tolist(), n_cal.tolist()
        from scipy.stats import beta  # heavy import, used once per scan

        alarms = []
        for w, (k, n) in enumerate(zip(counts, sizes, strict=True)):
            threshold = math.floor(alpha * (n + 1)) / (n + 1) + dkw_slack(n, self.delta)
            lower = 0.0 if k == 0 else float(beta.ppf(self.delta / windows, k, self.window - k + 1))
            if lower > threshold:
                first = rows[w * self.window].case_id
                alarms.append(DriftAlarm(w, first, self.window, k, lower, threshold))
        return DriftReport(alarms, windows, num_unseen)


def group_coverage(decisions: Sequence[GateDecision]) -> dict[str, float]:
    """Per-group coverage = 1 - reject rate on in-distribution decisions (G11, field-strength bins).

    ``unseen_group`` rows belong to no group and are not counted; a marginal gate reports one
    ``__marginal__`` group.
    """
    seen, rejected = Counter(), Counter()
    for d in decisions:
        if d.verdict == "unseen_group":
            continue
        name = d.group if d.group is not None else MARGINAL
        seen[name] += 1
        rejected[name] += d.verdict == "reject"
    return {name: 1.0 - rejected[name] / count for name, count in seen.items()}
