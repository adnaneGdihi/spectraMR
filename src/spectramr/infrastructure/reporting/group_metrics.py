"""Per-group reduction of per-sample validation rows (SPEC-LIFECYCLE-001 F7, F12). Prototype.

Shared by the worst-group report of group DRO and the forgetting matrix. Not called by any
reporter yet.
"""

from dataclasses import dataclass

import torch

from spectramr.data.splits.group_labels import GroupTuple, GroupVocabulary

__all__ = ["GroupMetricsReport", "group_metrics"]


@dataclass(frozen=True)
class GroupMetricsReport:
    """Mean per group, the sample count behind it, and the worst group."""

    per_group: dict[GroupTuple, float]
    counts: dict[GroupTuple, int]
    worst_group: GroupTuple
    worst_value: float


def group_metrics(
    values: torch.Tensor,
    group_index: torch.Tensor,
    vocabulary: GroupVocabulary,
    *,
    higher_is_better: bool,
) -> GroupMetricsReport:
    """Reduce ``values[N]`` by ``group_index[N]`` with one ``index_add_``, then read once.

    The worst group is the lowest mean when ``higher_is_better`` else the highest. A group with
    no sample is absent, and an index outside the vocabulary raises.

    SPEC-LIFECYCLE-001 F7, F12. Cost class: once per validation pass, one host read. Prototype,
    not measured.
    """
    raise NotImplementedError("SPEC-LIFECYCLE-001 F7")
