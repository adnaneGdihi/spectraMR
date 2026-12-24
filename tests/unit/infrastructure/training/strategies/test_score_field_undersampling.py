"""``score_field_undersampling``: the declared-undersampling record of score-field validation."""

from __future__ import annotations

import inspect

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.training.strategies.score_field_undersampling import (
    score_field_mask_seed,
    undersampling_record,
)


def test_a_missing_undersampling_block_raises() -> None:
    with pytest.raises(ValueError, match="undersampling"):
        undersampling_record(SimpleNamespace(config=SimpleNamespace()))


def test_the_declared_mask_seed_wins() -> None:
    assert score_field_mask_seed(7) == 7


def test_the_undeclared_mask_seed_follows_the_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from spectramr.core import seeding

    base = score_field_mask_seed(None)
    assert 0 <= base < 2**32
    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=9))
    assert score_field_mask_seed(None) != base
    pinned = replace(seeding.SeedPlan(master=0), overrides=(("mask", 11),))
    monkeypatch.setattr(seeding, "_ACTIVE", pinned)
    assert score_field_mask_seed(None) == pinned.stream("mask", "score_field") % 2**32 != base


def test_the_module_reads_no_run_seed() -> None:
    from spectramr.infrastructure.training.strategies import score_field_undersampling as mod

    assert "run.seed" not in inspect.getsource(mod)
