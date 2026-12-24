"""Observe spectramr_io's ``select:*`` ops firing (non-negotiable 16).

``spectramr_io.selection`` resolves ``dispatch.op`` at call time, so wrapping it records every
selection that reaches the extension from a production entry, whatever name the caller bound.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest


@contextmanager
def observe_select() -> Iterator[list[str]]:
    """Yield the list of ``select:*`` op names dispatched inside the block, in call order."""
    from spectramr_io import dispatch

    calls: list[str] = []
    real = dispatch.op

    def spy(name, *tensors, **kw):
        if name.startswith("select:"):
            calls.append(name)
        return real(name, *tensors, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dispatch, "op", spy)
        yield calls


@contextmanager
def observe_kth_value() -> Iterator[list[int]]:
    """Yield the ranks ``k`` of ``rank_select.kth_scalar``'s direct ``kth_value`` calls in the block."""
    from spectramr.core import rank_select

    ranks: list[int] = []
    real = rank_select._native.kth_value

    def spy(values, k):
        ranks.append(k)
        return real(values, k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rank_select._native, "kth_value", spy)
        yield ranks
