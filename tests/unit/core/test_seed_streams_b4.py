"""Golden draws of the B4 streams (strategies, validation, HPO, ablation): a change here is a rule change."""

from __future__ import annotations

import pytest

from spectramr.core.seed_streams import STREAM_SPECS, SeedStream
from spectramr.core.seeding import SeedPlan, active_plan, install_plan, require_plan, rng_scope

GOLDEN = {
    ("strategy_rng", ("ssdu",)): 3862617626238448887,
    ("strategy_split", ("ssdu",)): 7117556071743628592,
    ("validation_draw", ("dino", 0)): 8193408115178430803,
    ("validation_draw", ("global_rng", 5)): 2724970604074080146,
    ("stream_resume", ("_rng",)): 519966767545286241,
    ("ablation_axes", ()): 1233450166398147233,
    ("ablation_subset", ()): 7161187077646722365,
    ("hpo_study", (0,)): 389483569119353469,
    ("hpo_trial", (3,)): 2159458858970609354,
}


@pytest.mark.parametrize(("name", "scope"), sorted(GOLDEN))
def test_the_stream_seed_is_pinned(name, scope) -> None:
    assert SeedPlan(master=7).stream(name, *scope) == GOLDEN[(name, scope)]


def test_every_b4_stream_is_migrated() -> None:
    b4 = [s for s, spec in STREAM_SPECS.items() if "(B4)" in spec.owner]
    assert {s.value for s in b4} >= {n for n, _ in GOLDEN}
    assert all(STREAM_SPECS[s].migrated for s in b4)


def test_ablation_subsets_are_fixed_across_replicates() -> None:
    assert SeedPlan(master=1).stream("ablation_subset") == SeedPlan(master=2).stream(
        "ablation_subset"
    )


def test_the_study_stream_is_independent_of_the_arms_run_seed() -> None:
    assert SeedPlan(master=5).stream("hpo_study", 0) == SeedPlan(master=5, split=9).stream(
        "hpo_study", 0
    )
    assert SeedStream.HPO_STUDY.value == "hpo_study"


def test_rng_scope_repeats_and_restores_the_callers_stream() -> None:
    import torch

    torch.manual_seed(3)
    expected_next = torch.rand(2)
    torch.manual_seed(3)
    with rng_scope("cpu", 11):
        first = torch.rand(2)
    with rng_scope("cpu", 11):
        assert torch.equal(first, torch.rand(2))
    assert torch.equal(torch.rand(2), expected_next)


def test_require_plan_refuses_when_none_is_installed(monkeypatch) -> None:
    from spectramr.core import seeding

    monkeypatch.setattr(seeding, "_ACTIVE", None)
    with pytest.raises(RuntimeError, match="no SeedPlan"):
        require_plan()
    plan = SeedPlan(master=1)
    install_plan(plan)
    assert active_plan() is plan and require_plan() is plan
