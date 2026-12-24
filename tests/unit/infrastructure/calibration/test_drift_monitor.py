"""SPEC-LIFECYCLE-001 U10/U4: DriftMonitor and group coverage."""

import random


from spectramr.config.schemas.ood_gate import GateDecision
from spectramr.infrastructure.calibration.drift_monitor import DriftMonitor, group_coverage


def _decisions(p_values, group=None, alpha=0.1, n=99):
    return [
        GateDecision(
            case_id=f"c{i}", score=0.0, group=group, p_value=p, alpha=alpha, n_group=n,
            verdict="reject" if p <= alpha else "accept",
            action="flagged" if p <= alpha else "model",
        )
        for i, p in enumerate(p_values)
    ]  # fmt: skip


def test_a_null_run_alarms_in_at_most_five_percent_of_200_seeds():
    alarmed = 0
    for seed in range(200):
        rng = random.Random(seed)
        alarmed += bool(
            DriftMonitor(window=50, delta=0.01).scan(_decisions([rng.random() for _ in range(300)]))
        )
    assert alarmed <= 10


def test_a_three_sigma_shift_after_t0_alarms_in_a_later_window():
    rng = random.Random(0)
    p = [rng.random() for _ in range(100)] + [
        0.001
    ] * 200  # after t0 every score is far above the table
    alarms = DriftMonitor(window=50, delta=0.01).scan(_decisions(p))
    assert alarms and min(a.window_index for a in alarms) >= 2


def test_windows_do_not_overlap():
    alarms = DriftMonitor(window=50, delta=0.01).scan(_decisions([0.001] * 200))
    assert [a.window_index for a in alarms] == [0, 1, 2, 3]


def test_group_coverage_per_field_bin_is_at_least_one_minus_alpha_minus_tol():
    rng = random.Random(1)
    decisions = _decisions([rng.random() for _ in range(2000)], group="1.5T") + _decisions(
        [rng.random() for _ in range(2000)], group="3T"
    )
    cov = group_coverage(decisions)
    assert set(cov) == {"1.5T", "3T"} and all(c >= 1 - 0.1 - 0.03 for c in cov.values())


def test_unseen_group_rows_are_counted_not_silently_dropped():
    rows = [
        GateDecision("u", 0.0, None, 0.0, 0.1, 0, "unseen_group", "flagged") for _ in range(60)
    ] + _decisions([0.5] * 50)
    report = DriftMonitor(window=50, delta=0.01).scan_report(rows)
    assert (report.num_unseen_group, report.num_windows, report.alarms) == (60, 1, [])
    only_unseen = DriftMonitor(window=50, delta=0.01).scan_report(rows[:60])
    assert only_unseen.num_unseen_group == 60 and only_unseen.num_windows == 0
