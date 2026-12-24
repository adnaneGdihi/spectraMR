"""The worst-group validation loss of a ``group_dro`` run, injected as one pass-level column."""

import torch

from spectramr.models.losses.group_dro import GroupDROLoss

WORST_GROUP_KEY = "val_worst_group_loss"


def inject_worst_group_loss(strategy, val_accum, val_finite, val_seen, val_samples) -> None:
    """Add ``val_worst_group_loss`` so the pass mean (sample-weighted, rank-summed) equals it.

    Runs on every rank before the validation reduce: the per-group sums are pooled inside
    ``pop_worst_group_loss``, so each rank holds the same worst value and the later
    ``sum(worst * n_r) / sum(n_r)`` returns it. The worst group's index is stamped as a
    second column, ``val_worst_group_index``.
    """
    losses = getattr(getattr(strategy, "env", None), "losses", None) or {}
    modules = [m for loss in losses.values() for m in loss.modules() if isinstance(m, GroupDROLoss)]
    if not modules:
        return
    if len(modules) > 1:
        raise ValueError(
            f"{len(modules)} group_dro losses are declared; the pass reports one worst group"
        )
    worst, group = modules[0].pop_worst_group_loss()
    n = float(val_samples)
    for key, value in ((WORST_GROUP_KEY, worst), ("val_worst_group_index", group.to(worst.dtype))):
        ok = torch.isfinite(value)
        val_accum[key] = torch.where(ok, value * n, torch.zeros_like(value))
        val_finite[key] = ok.to(torch.float32) * n
        val_seen[key] = n
