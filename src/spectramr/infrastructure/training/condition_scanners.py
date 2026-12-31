"""Held-out scores of a run per scanner, those it never trained on marked."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from spectramr.core.condition_schedule import Cell

__all__ = ["scanner_scores"]


def scanner_scores(
    scored: Sequence[tuple[Cell, float]], trained: set[str]
) -> dict[str, dict[str, Any]]:
    """Per scanner the mean of its cells' log ratios, how many cells it is of, and ``held_out``."""
    by_scanner: dict[str, list[float]] = {}
    for cell, value in scored:
        by_scanner.setdefault(cell.preset, []).append(value)
    return {
        name: {"y": sum(v) / len(v), "cells": len(v), "held_out": name not in trained}
        for name, v in by_scanner.items()
    }
