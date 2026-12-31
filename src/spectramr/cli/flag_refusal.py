"""One refusal for a flag that is set on a route which would not read it."""

import argparse
from collections.abc import Iterable

__all__ = ["refuse_flags"]


def refuse_flags(args: argparse.Namespace, route: str, names: Iterable[str]) -> None:
    """Raise when an attribute of ``args`` in ``names`` is set: neither absent, None nor False."""
    values = {n: getattr(args, n, None) for n in names}
    # By identity: 0 is a value a flag can carry.
    found = [n for n, v in values.items() if v is not None and v is not False]
    if found:
        flags = ", ".join(f"--{n.replace('_', '-')}" for n in found)
        raise SystemExit(f"{flags} is not read with {route}; drop it")
