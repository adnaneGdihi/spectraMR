"""Whether a plotter callable takes a given keyword.

Split out of :mod:`spectramr.infrastructure.reporting.plotters`.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any


def _accepts(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return True
    if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        return True
    return name in sig.parameters
