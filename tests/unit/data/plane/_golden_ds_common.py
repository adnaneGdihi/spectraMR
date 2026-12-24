"""Shared pieces of the ``datasets`` goldens: a precision mode for the length of a block, an item
as digestible values (with its image aliasing), and a dataset read in full."""

from __future__ import annotations

from contextlib import contextmanager

from tests.unit.data.plane._golden_common import view

MODES = ("single", "double", "half", "header")


@contextmanager
def precision(mode: str):
    from spectramr.data.precision import PrecisionPlan, configure_precision

    configure_precision(PrecisionPlan(mode=mode))
    try:
        yield
    finally:
        configure_precision(PrecisionPlan())


def aliasing(item) -> list:
    """Which image entries share storage, and which are the same object."""
    images = [k for k, v in item.items() if hasattr(v, "affine")]
    return [
        (a, b, item[a].data.data_ptr() == item[b].data.data_ptr(), item[a] is item[b])
        for i, a in enumerate(images)
        for b in images[i + 1 :]
    ]


def item_view(item, root: str | None = None) -> list:
    return [view(item, root), aliasing(item)]


def read_all(ds, root: str | None = None) -> list:
    """The split records, the length and every item of ``ds``."""
    records = view(ds.split_records(), root) if hasattr(ds, "split_records") else None
    return [records, len(ds), [item_view(ds[i], root) for i in range(len(ds))]]
