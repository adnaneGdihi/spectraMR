"""Scans over the key NAMES of a ``model_kwargs`` mapping, for the refusal rules.

A refusal judges which keys an arm declares (a namespace it cannot read, a key outside
the known set, a key a message names), not what a key holds. Each function returns names.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

__all__ = ["keys_inside", "keys_named_in", "keys_outside", "keys_with_prefix"]


def keys_with_prefix(
    kw: Mapping[str, Any], prefix: str, *, unset: tuple[Any, ...] = ()
) -> list[str]:
    """The sorted keys under ``prefix``, skipping a key whose value is in ``unset``."""
    return sorted(k for k, v in kw.items() if k.startswith(prefix) and v not in unset)


def keys_outside(kw: Mapping[str, Any], known: Collection[str]) -> list[str]:
    """The sorted keys not in ``known``."""
    return sorted(k for k in kw if k not in known)


def keys_inside(kw: Mapping[str, Any], names: Collection[str]) -> list[str]:
    """The sorted keys in ``names``."""
    return sorted(k for k in kw if k in names)


def keys_named_in(kw: Mapping[str, Any], text: str) -> tuple[str, ...]:
    """The keys ``text`` names as a whole word, in the mapping's order."""
    return tuple(k for k in kw if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text))
