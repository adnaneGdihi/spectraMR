"""How a row of ``ITEM_OPTIONS`` is written: which kinds of item read an option, and what turns it on."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

__all__ = ["ANY", "PLAYED", "OptionRow", "field", "option", "rows"]

PLAYED = "scan session stack course"
ANY = f"{PLAYED} volume"


class OptionRow(NamedTuple):
    kinds: frozenset[str]
    #: The YAML paths of ``config`` that turn the option on; None: declared outside
    #: ``data.scanner_twin``, so its reader passes the paths to :func:`item_refusal`.
    used: Callable[[Any], list[str]] | None


def field(name: str) -> Callable[[Any], list[str]]:
    return lambda c: [f"scanner_twin.{name}"] if getattr(c, name) else []


def rows(table: str, name: str, on: Callable[[Any], bool]) -> Callable[[Any], list[str]]:
    def used(config: Any) -> list[str]:
        return [
            f"scanner_twin.{table}.{k}.{name}" for k, r in getattr(config, table).items() if on(r)
        ]

    return used


def option(kinds: str, used: Callable[[Any], list[str]] | None) -> OptionRow:
    return OptionRow(frozenset(kinds.split()), used)
