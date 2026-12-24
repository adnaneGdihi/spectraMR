"""Fitness function: the SeedPlan is the one source of seeds, so ``run.seed`` is read only to build it.

A consumer that reads ``config.run.seed`` and derives its own number from it is a stream the plan
cannot name, stamp or override with ``run.seeds``. The reads that predate the gate are baselined per
file with a count that may only fall; ``core/seeding`` and the config schemas, which build the plan,
are exempt.
"""

from __future__ import annotations

import ast

import pytest

from ._fitness_lib import _parse, grown_measurements, iter_src_files, load_baseline, ratchet, rel

pytestmark = pytest.mark.architecture

BASELINE = "run_seed_reads.txt"
HEADER = "Reads of run.seed beside spectramr.core.seeding (the SeedPlan); counts may only fall"
EXEMPT_PREFIXES = (
    "src/spectramr/core/seed",
    "src/spectramr/config/",
)


def run_seed_reads(tree: ast.Module) -> int:
    """Loads of ``<x>.run.seed`` or ``run.seed`` in ``tree``."""
    n = 0
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Attribute) and node.attr == "seed"):
            continue
        if not isinstance(node.ctx, ast.Load):
            continue
        base = node.value
        if (isinstance(base, ast.Attribute) and base.attr == "run") or (
            isinstance(base, ast.Name) and base.id == "run"
        ):
            n += 1
    return n


def scan_run_seed_reads() -> set[str]:
    offenders: set[str] = set()
    for path in iter_src_files():
        if rel(path).startswith(EXEMPT_PREFIXES):
            continue
        tree = _parse(path)
        if tree is None:
            raise AssertionError(f"{rel(path)} does not parse; the run.seed gate cannot read it")
        if n := run_seed_reads(tree):
            offenders.add(f"{rel(path)} ({n} sites)")
    return offenders


def test_no_new_run_seed_read_beside_the_plan() -> None:
    current = scan_run_seed_reads()
    new = ratchet(BASELINE, current, header=HEADER)
    grown = grown_measurements(load_baseline(BASELINE), current)
    assert not new and not grown, (
        "Draw the seed from a SeedPlan stream (plan.stream / plan.generator), or build the plan "
        "from the settings; never derive a number from run.seed.\n"
        f"new: {sorted(new)}\ngrown: {grown}"
    )


_RED = {
    "config_run_seed": "s = config.run.seed",
    "self_config_run_seed": "s = self.config.run.seed",
    "settings_run_seed_in_call": "f(seed=settings.run.seed)",
    "bare_run_seed": "s = run.seed",
    "int_wrapped": "s = int(cfg.run.seed)",
    "arithmetic": "s = cfg.run.seed + 1",
    "inside_a_method": "class A:\n    def f(self):\n        return self.config.run.seed",
    "keyword_default": "def f(seed=cfg.run.seed):\n    pass",
}
_GREEN = {
    "plan_stream": "s = plan.stream('mask')",
    "other_seed_attribute": "s = cfg.optimizer.seed",
    "run_seeds_block": "s = cfg.run.seeds.split",
    "run_other_field": "s = cfg.run.device",
    "write_context": "cfg.run.seed = 3",
    "plain_name": "seed = 3",
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_planted_run_seed_read_is_counted(shape: str) -> None:
    assert run_seed_reads(ast.parse(_RED[shape])) == 1


@pytest.mark.parametrize("shape", sorted(_GREEN))
def test_compliant_code_is_not_counted(shape: str) -> None:
    assert run_seed_reads(ast.parse(_GREEN[shape])) == 0


def test_only_plan_construction_is_exempt() -> None:
    assert EXEMPT_PREFIXES == ("src/spectramr/core/seed", "src/spectramr/config/")
    assert not any(e.startswith(EXEMPT_PREFIXES) for e in scan_run_seed_reads())
