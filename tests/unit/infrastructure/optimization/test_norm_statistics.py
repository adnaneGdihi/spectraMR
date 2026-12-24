"""SPEC-LIFECYCLE-001 C2: running-statistic recompute."""

import pytest
import torch
from torch import nn

from spectramr.infrastructure.optimization.norm_statistics import (
    NormStatReport,
    recompute_norm_statistics,
)


def test_the_report_is_frozen_and_counts_are_non_negative():
    report = NormStatReport(applicable=False, n_modules=0, n_batches=0)
    with pytest.raises(ValueError):
        report.applicable = True  # type: ignore[misc]
    with pytest.raises(ValueError):
        NormStatReport(applicable=True, n_modules=-1, n_batches=0)


def test_batch_norm_statistics_change_after_recompute():
    model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)).eval()
    before = model[1].running_mean.clone()
    data = [torch.randn(32, 4) + 5.0 for _ in range(3)]
    report = recompute_norm_statistics(model, data, max_batches=3)
    assert report == NormStatReport(applicable=True, n_modules=1, n_batches=3)
    assert not torch.allclose(model[1].running_mean, before)
    assert not model.training


def test_instance_norm_reports_not_applicable():
    model = nn.Sequential(nn.Conv1d(1, 2, 3), nn.InstanceNorm1d(2)).eval()
    report = recompute_norm_statistics(model, [torch.randn(2, 1, 8)], max_batches=1)
    assert report == NormStatReport(applicable=False, n_modules=0, n_batches=0)


def test_running_stat_modules_lists_only_batch_norms_that_track_statistics():
    from spectramr.infrastructure.optimization.norm_statistics import running_stat_modules

    model = nn.Sequential(
        nn.BatchNorm2d(2), nn.BatchNorm2d(2, track_running_stats=False), nn.InstanceNorm2d(2), nn.GroupNorm(1, 2)
    )
    assert running_stat_modules(model) == [model[0]]
