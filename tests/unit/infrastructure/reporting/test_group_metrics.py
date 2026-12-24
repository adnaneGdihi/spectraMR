"""``group_metrics`` prototype (SPEC-LIFECYCLE-001 F7, F12): the worst-group report."""

import pytest
import torch

from spectramr.data.splits.group_labels import GroupTuple, GroupVocabulary
from spectramr.infrastructure.reporting.group_metrics import GroupMetricsReport, group_metrics


def _vocab() -> GroupVocabulary:
    a = GroupTuple(1.5, "ge", None, None, None, None)
    b = GroupTuple(3.0, "siemens", None, None, None, None)
    return GroupVocabulary.from_tuples([a, b])


def test_the_report_shape() -> None:
    t = _vocab().tuples[0]
    r = GroupMetricsReport({t: 1.0}, {t: 2}, t, 1.0)
    assert (r.worst_group, r.worst_value) == (t, 1.0)


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="SPEC-LIFECYCLE-001 F7")
def test_the_worst_group_is_the_lowest_mean_when_higher_is_better() -> None:
    vocab = _vocab()
    values = torch.tensor([0.9, 0.8, 0.2, 0.4])
    report = group_metrics(values, torch.tensor([0, 0, 1, 1]), vocab, higher_is_better=True)
    assert report.worst_group == vocab.tuples[1]
    assert abs(report.worst_value - 0.3) < 1e-6
    assert report.counts[vocab.tuples[0]] == 2


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="SPEC-LIFECYCLE-001 F7")
def test_an_index_outside_the_vocabulary_raises() -> None:
    with pytest.raises(ValueError, match="-1"):
        group_metrics(torch.ones(2), torch.tensor([0, -1]), _vocab(), higher_is_better=True)
