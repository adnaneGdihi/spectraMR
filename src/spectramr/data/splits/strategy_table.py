"""The one table from ``data.split`` vocabulary to a ``spectramr_io.split_records`` strategy.

``loso`` / ``holdout_site`` / ``test_sites`` / ``train_sites`` (a site held out), ``loso_subject``
(``holdout_subject`` or ``loso_fold``), ``subjects`` (``val_subjects`` / ``test_subjects``) and the
manifest ``split_hint`` all land here; no route builds a strategy dict of its own. The crate owns
every refusal, so this module translates and never validates.
"""

from __future__ import annotations

import typing
from collections.abc import Callable
from typing import Any

from spectramr.config.schemas.data.split_domain import DataSplitConfigSchema
from spectramr.data.splits.split_utils import normalise_identities

__all__ = [
    "crate_select",
    "hold_test_sites",
    "pre_split_indices",
    "random_strategy",
    "site_holdout_strategy",
    "strategy_for",
]

Strategy = dict[str, Any]


def _fold(values: Any) -> list[str]:
    """A scalar or list of identities in the form the crate requires (stripped, casefolded)."""
    if values is None:
        return []
    return normalise_identities([values] if isinstance(values, str) else values)


def _subjects_strategy(split: Any) -> Strategy:
    return {
        "kind": "pre_split",
        "by": "subjects",
        "val": _fold(split.val_subjects),
        "test": _fold(split.test_subjects),
    }


def _loso_subject_strategy(split: Any) -> Strategy:
    held: Strategy = (
        {"fold": int(split.loso_fold or 0)}
        if split.holdout_subject is None
        else {"held_out": _fold(split.holdout_subject)}
    )
    out: Strategy = {"kind": "leave_one_out", "axis": "subject", "val": "held", **held}
    if split.test_subjects:
        out["test"] = _fold(split.test_subjects)
    return out


#: ``data.split.type`` values that name a subject partition, each with its strategy builder.
_SUBJECT_PARTITIONS: dict[str, Callable[[Any], Strategy]] = {
    "subjects": _subjects_strategy,
    "loso_subject": _loso_subject_strategy,
}
#: Every type the schema accepts; the guard below refuses anything else rather than reading it as random.
_SPLIT_TYPES = frozenset(typing.get_args(DataSplitConfigSchema.model_fields["type"].annotation))


def strategy_for(split: Any, *, test_fraction: float = 0.0, has_hints: bool = False) -> Strategy:
    """The crate strategy ``split`` declares.

    ``has_hints`` selects ``pre_split`` by the manifest's own ``split_hint`` column. An unknown
    ``split.type`` raises (non-negotiable 3).
    """
    kind = split.type
    if kind in _SUBJECT_PARTITIONS:
        return _SUBJECT_PARTITIONS[kind](split)
    if kind not in _SPLIT_TYPES:
        raise ValueError(f"data.split.type {kind!r} has no spectramr_io strategy")
    # The split_hint route refuses holdout_site / test_sites before it reads the hints.
    if has_hints:
        return {"kind": "pre_split", "by": "hints"}
    # Every loader route that is not a subject partition holds a declared holdout_site out.
    if kind == "loso" or split.holdout_site:
        return site_holdout_strategy(
            split.holdout_site, train_values=split.train_sites, test=split.test_sites
        )
    if split.test_sites:
        # A random validation fraction over the sites that are not test sites.
        return {
            "kind": "leave_one_out",
            "axis": "site",
            "held_out": _fold(split.test_sites),
            "val": float(split.validation_fraction),
            "test": "held",
            "group_by_identity": True,
        }
    return random_strategy(split.validation_fraction, test_fraction)


def random_strategy(val_fraction: float, test_fraction: float = 0.0) -> Strategy:
    """A seeded subject-grouped random partition."""
    return {
        "kind": "random",
        "val_fraction": float(val_fraction),
        "test_fraction": float(test_fraction),
        "group_by_identity": True,
    }


def site_holdout_strategy(held_out: Any, *, train_values: Any = None, test: Any = None) -> Strategy:
    """Leave ``held_out`` sites out as validation; ``train_values`` restricts train, ``test``
    holds further sites out as test."""
    out: Strategy = {
        "kind": "leave_one_out",
        "axis": "site",
        "held_out": _fold(held_out),
        "val": "held",
    }
    if test:
        out["test"] = _fold(test)
    if train_values:
        out["train_values"] = _fold(train_values)
    return out


def hold_test_sites(split: Any) -> Strategy:
    """Hold ``split.test_sites`` out of an already split train + validation pool (test = val side)."""
    return site_holdout_strategy(split.test_sites)


def pre_split_indices(val: list[int]) -> Strategy:
    """The sides a route already decided, by record index (no test side)."""
    return {"kind": "pre_split", "by": "indices", "val": list(val), "test": []}


def crate_select(split: Any, few_shot_seed: int | None) -> dict[str, Any] | None:
    """The crate ``select`` of a split call: the ``max_{train,val}_subjects`` caps and, with a
    seed, the few-shot draw on train.

    ``None`` when ``split`` declares neither. Few-shot beside a train cap is passed through, and
    the crate refuses the pair.
    """
    out: dict[str, Any] = {}
    caps = {
        side: int(cap)
        for side in ("train", "val")
        if (cap := getattr(split, f"max_{side}_subjects", None)) is not None
    }
    if caps:
        out["caps"] = caps
    if split.few_shot is not None:
        if few_shot_seed is None:
            raise ValueError("a few-shot draw needs its seed")
        out["few_shot"] = (int(split.few_shot.num_subjects), int(few_shot_seed))
    return out or None
