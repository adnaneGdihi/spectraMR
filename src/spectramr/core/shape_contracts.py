"""Runtime shape contracts: the one owner of the optional jaxtyping + beartype pair.

``@shape_checked`` enforces a function's jaxtyping annotations at call time when both
packages are importable, and returns the function unchanged otherwise. Each package is
imported on its own (non-negotiable 18): the copies this module replaced imported both in
one ``try``, so a missing beartype also switched off an installed jaxtyping and the state
read as "neither installed" (#341). beartype is not yet a declared dependency; the
annotations it would enforce still need fixing first (#1618).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

try:
    import jaxtyping as _jaxtyping

    HAVE_JAXTYPING = True
except ImportError:
    _jaxtyping = None
    HAVE_JAXTYPING = False

try:
    import beartype as _beartype

    HAVE_BEARTYPE = True
except ImportError:
    _beartype = None
    HAVE_BEARTYPE = False

#: Both halves are needed: jaxtyping supplies the shape memo, beartype the checker.
CONTRACTS_ACTIVE = HAVE_JAXTYPING and HAVE_BEARTYPE

if not CONTRACTS_ACTIVE:
    logger.info(
        "Shape contracts are off: %s not importable, so @shape_checked is a no-op.",
        " and ".join(
            name
            for name, ok in (("jaxtyping", HAVE_JAXTYPING), ("beartype", HAVE_BEARTYPE))
            if not ok
        ),
    )


def shape_checked[F: Callable[..., Any]](fn: F) -> F:
    """Check ``fn``'s jaxtyping annotations per call when contracts are active."""
    if not CONTRACTS_ACTIVE:
        return fn
    checked: F = _jaxtyping.jaxtyped(typechecker=_beartype.beartype)(fn)
    return checked
