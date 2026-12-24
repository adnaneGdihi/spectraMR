"""Seed lookups for sites that run without a plan in hand (a kernel, a metric, a corpus builder).

A fixed-by-design stream and a split-root stream resolve without a run (the split defaults to 42);
a master-rooted stream needs the run's plan, so asking for one with none installed raises.
"""

from __future__ import annotations

from spectramr.core.seed_streams import STREAM_SPECS, Root, SeedStream
from spectramr.core.seeding import SeedPlan, active_plan


def stream_seed(name: str, *scope: int | str) -> int:
    """Seed of stream ``name`` under the installed plan (rank-keyed streams use its data rank)."""
    plan = active_plan()
    if plan is None:
        if STREAM_SPECS[SeedStream(name)].root is Root.MASTER:
            raise RuntimeError(
                f"seed stream {name!r} derives from run.seed but no plan is installed"
            )
        plan = SeedPlan(master=0)
    return plan.stream(name, *scope)


def fixed_seed(name: str) -> int:
    """A fixed-by-design stream's constant, or the user's ``run.seeds.<name>`` override."""
    if not STREAM_SPECS[SeedStream(name)].verbatim:
        raise ValueError(f"seed stream {name!r} is not a fixed-by-design stream")
    return stream_seed(name)


def fixed_seed_with_alias(name: str, alias: int | None, alias_field: str) -> int:
    """``fixed_seed(name)``, or a deprecated config field's value; setting both raises."""
    if alias is None:
        return fixed_seed(name)
    plan = active_plan()
    if plan is not None and name in dict(plan.overrides):
        raise ValueError(f"{alias_field} and run.seeds.{name} both set; keep run.seeds.{name} only")
    return alias
