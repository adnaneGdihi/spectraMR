"""Held-out scores per scanner."""

from spectramr.core.condition_schedule import Cell
from spectramr.infrastructure.training.condition_scanners import scanner_scores


def test_scores_are_the_mean_over_the_scanners_cells_and_untrained_ones_are_marked():
    scored = [(Cell("brain/healthy", "brain", p, s), v)
              for p, s, v in (("t1w", "a", 1.0), ("t2w", "a", 3.0), ("t1w", "b", -1.0))]  # fmt: skip
    assert scanner_scores(scored, {"a"}) == {
        "a": {"y": 2.0, "cells": 2, "held_out": False},
        "b": {"y": -1.0, "cells": 1, "held_out": True},
    }
