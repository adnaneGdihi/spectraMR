"""Facts the ``dispatch/health_check_manifest`` Bend law is proved over.

The law (``verification/bend/dispatch/health_check_manifest/``) owns the rule that every
``check_*`` on ``ConfigHealthChecker`` runs exactly once, in manifest order, unless
``KNOWN_INERT`` names it. This module only reads the live class: the defined methods, the
calls in ``run_all_checks`` in source order, and the orphan/stale decision that the
differential compares with the proven model. Reading ``run_all_checks`` statically is
complete because every append/extend in it is unconditional.
"""

from __future__ import annotations

import ast
import inspect
import textwrap

__all__ = [
    "KNOWN_INERT",
    "defined_check_methods",
    "invoked_check_sequence",
    "orphan_verdict",
]

#: Deliberately-unwired checks, each with a one-line reason; removing one is the goal.
KNOWN_INERT: dict[str, str] = {}


def defined_check_methods() -> set[str]:
    from spectramr.infrastructure.validation.config_health_checker import (
        ConfigHealthChecker,
    )

    return {
        name
        for name, _ in inspect.getmembers(ConfigHealthChecker, inspect.isfunction)
        if name.startswith("check_")
    }


def invoked_check_sequence(source: str | None = None) -> list[str]:
    """Every ``self.check_*`` named in ``run_all_checks``, in source order, repeats kept.

    ``source`` is the method's own text; the live method is read when it is None.
    """
    if source is None:
        from spectramr.infrastructure.validation.config_health_checker import (
            ConfigHealthChecker,
        )

        source = inspect.getsource(ConfigHealthChecker.run_all_checks)
    tree = ast.parse(textwrap.dedent(source))
    # ast.walk is breadth-first, so source order comes from the positions.
    hits = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr.startswith("check_")
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ]
    return [n.attr for n in sorted(hits, key=lambda n: (n.lineno, n.col_offset))]


def orphan_verdict(
    defined: set[str], invoked: set[str], inert: set[str]
) -> tuple[set[str], set[str]]:
    """``(orphaned, stale)``: defined checks never invoked nor allowlisted, and allowlist
    entries that are invoked or no longer defined."""
    return defined - invoked - inert, inert - (defined - invoked)
