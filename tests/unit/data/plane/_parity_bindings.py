"""Skip a plane test that probes a binding only a ``--features parity`` spectramr_io build has.

The production wheel drops those bindings (``scripts/ci/spectramr_io_parity_only.txt``, generated
from the crate). A name missing from that list is a production binding, so asking for it raises at
import rather than skipping: a lost production binding must stay a failure.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from spectramr.data.plane._native import native

_LIST = Path(__file__).resolve().parents[4] / "scripts" / "ci" / "spectramr_io_parity_only.txt"


@cache
def _listed() -> frozenset[str]:
    lines = _LIST.read_text().splitlines()
    return frozenset(x.strip() for x in lines if x.strip() and not x.startswith("#"))


def parity_only(*names: str, owner: str) -> pytest.MarkDecorator:
    """``skipif`` the wheel lacks any of ``names``; ``owner`` is the crate file registering them."""
    if stray := sorted(set(names) - _listed()):
        raise ValueError(f"{stray} are not parity-only bindings ({_LIST.name}); call them directly")
    missing = sorted(n for n in names if not hasattr(native, n))
    return pytest.mark.skipif(
        bool(missing),
        reason=f"needs a `--features parity` spectramr_io build ({', '.join(missing)}; {owner})",
    )
