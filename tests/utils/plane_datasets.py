"""Swap one plane dataset class for a test double at the seam the instantiator reads (``PLANE``)."""

from __future__ import annotations

from typing import Any

import pytest

from spectramr.data.plane_spec.chain_classes import PLANE


def stub_dataset(monkeypatch: pytest.MonkeyPatch, name: str, stub: Any) -> None:
    """``PLANE.dataset(name)`` returns ``stub``; other names resolve as before."""
    resolve = PLANE.dataset
    monkeypatch.setitem(
        PLANE.__dict__, "dataset", lambda wanted: stub if wanted == name else resolve(wanted)
    )
