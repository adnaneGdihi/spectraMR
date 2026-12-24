"""Guard rungs and cascade means decide as the proven model of ``measure/selection_admissibility``.

Guard rungs and ladders go through the real health check; rung sets through the
strategy's two cascade-mean stampers.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
from bend_toolchain import (
    BEND_ROOT,
    assert_agrees,
    assert_covers,
    bend_bool,
    cases_program,
    caught,
    plant,
)

from spectramr.config.schemas.validation import ValidationSelectionConfigSchema
from spectramr.core.cascade_levels import resolve_cascade_levels
from spectramr.infrastructure.training.strategies.diffusion import cascade_stamps
from spectramr.infrastructure.training.strategies.diffusion import strategy as diffusion
from spectramr.infrastructure.training.strategies.selection_rules import required_metrics
from spectramr.infrastructure.validation.config_health import checkpoint_selection as chc
from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "measure" / "selection_admissibility" / "model.bend"
LADDER = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 32.0)
_ENC = """def venc(v: M.Verdict) -> U32:
  match v:
    case M.Clear{}:
      0
    case M.Refuse{}:
      1

def senc(s: M.Stamp) -> U32:
  match s:
    case M.NoStamp{}:
      0
    case M.Mean{}:
      1
    case M.Partial{}:
      2
"""


def _guard_cases(seed: int = 4081) -> list[tuple]:
    rng = random.Random(seed)
    out = []
    for _ in range(240):
        rule = rng.choice(["none", "guarded_ring_fidelity", "guarded_hfen_vs_zf"])
        authored = rng.random() < 0.5
        rungs = [8.0] if rng.random() < 0.3 else sorted(rng.sample(LADDER, rng.choice([1, 2])))
        ladder = sorted(rng.sample(LADDER, rng.choice([2, 3, 4])))
        declared = rng.random() < 0.7
        out.append((rule, authored, rungs, ladder, declared))
    return out


GUARDS = _guard_cases()


def _guard_config(case: tuple) -> SimpleNamespace:
    rule, authored, rungs, ladder, declared = case
    selection = (
        ValidationSelectionConfigSchema(rule=rule, guard_accelerations=rungs)
        if authored
        else ValidationSelectionConfigSchema(rule=rule)
    )
    compute = list(required_metrics(rule)) if declared else list(required_metrics(rule))[1:]
    return SimpleNamespace(
        validation=SimpleNamespace(
            selection=selection,
            cascade=SimpleNamespace(levels=ladder),
            scoring=SimpleNamespace(compute=compute),
        )
    )


def _py_guard(case: tuple, cls=ConfigHealthChecker) -> int:
    return 0 if cls.check_selection_rule_metrics_declared(None, _guard_config(case)).passed else 1


def _bend_guard(case: tuple) -> str:
    rule, authored, *_ = case
    cfg = _guard_config(case).validation
    rs = cfg.selection.guard_accelerations
    has = set(required_metrics(rule)) <= set(cfg.scoring.compute)
    u32 = lambda xs: "[" + ", ".join(str(round(float(x) * 1000)) for x in xs) + "]"  # noqa: E731
    return (
        f"venc(M.guard_check({bend_bool(rule == 'none')}, {bend_bool(authored)}, {u32(rs)}, "
        f"{u32(resolve_cascade_levels(cfg))}, {bend_bool(has)}))"
    )


MEANS = [
    (c, ps)
    for c in (True, False)
    for ps in [
        (True, True, True),
        (True, False, True),
        (False, False, False),
        (False, True, False),
        (True,),
    ]
]
LEVELS = (2, 8, 32)


def _mean_metrics(ps: tuple[bool, ...]) -> dict[str, float]:
    m: dict[str, float] = {}
    for level, present in zip(LEVELS, ps, strict=False):
        m[f"val_psnr_{level}x"] = 30.0
        m[f"val_hfen_{level}x"] = 0.4
        m[f"val_zf_hfen_{level}x"] = 0.8 if present else 0.0
        if not present:
            del m[f"val_psnr_{level}x"]
    return m


def _py_mean(case: tuple, cls=diffusion.DiffusionTrainingStrategy) -> tuple[int, int]:
    complete, ps = case
    levels = list(LEVELS[: len(ps)])
    zf, acc = _mean_metrics(ps), _mean_metrics(ps)
    cls._stamp_zf_normalised_mean(zf, levels, complete=complete)
    cls._stamp_accel_mean(acc, levels, ["psnr"], complete=complete)
    code = lambda m, base: 1 if f"{base}_mean" in m else 2 if f"{base}_mean_partial" in m else 0  # noqa: E731
    return code(zf, "val_hfen_vs_zf"), code(acc, "val_psnr")


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[str, list]:
    calls = [_bend_guard(g) for g in GUARDS]
    for complete, ps in MEANS:
        lst = "[" + ", ".join(bend_bool(p) for p in ps) + "]"
        calls += [
            f"senc(M.zf_mean({bend_bool(complete)}, {lst}))",
            f"senc(M.accel_mean({bend_bool(complete)}, {lst}))",
        ]
    out = bend_cases("selection_stamps", cases_program(calls, defs=_ENC), model=MODEL)
    means = out[len(GUARDS) :]
    return {"guard": out[: len(GUARDS)], "mean": list(zip(means[::2], means[1::2], strict=True))}


def test_guard_rungs_match_the_proven_model(bend_side) -> None:
    assert_agrees(GUARDS, _py_guard, bend_side["guard"])


def test_cascade_means_match_the_proven_model(bend_side) -> None:
    assert_agrees(MEANS, lambda c: tuple(_py_mean(c)), [tuple(x) for x in bend_side["mean"]])


def test_cases_cover_every_route(bend_side) -> None:
    assert_covers(bend_side["guard"], (0, 1), "guard verdict")
    assert_covers([z for z, _ in bend_side["mean"]], (0, 1, 2), "zf mean stamp")
    assert_covers(
        {(g[0] == "none", g[1]) for g in GUARDS}, [(a, b) for a in (0, 1) for b in (0, 1)]
    )


def test_accel_mean_is_partial_over_a_missing_rung() -> None:
    """A complete cascade whose rung lacks the metric stamped `_mean` before the fix."""
    assert _py_mean((True, (True, False, True))) == (2, 2)


@pytest.mark.parametrize(
    "old", ["        if unvalidated:", "            if authored or rungs != [8.0]:"]
)
def test_planted_guard_mutant_is_caught(old, bend_side) -> None:
    cls = plant(chc, old, old.replace(old.strip(), "if False:"), "CheckpointSelectionHealthChecks")
    assert caught(_py_guard, zip(GUARDS, bend_side["guard"], strict=True), cls=cls)


@pytest.mark.parametrize(
    "old,new",
    [
        ("            complete = False\n            continue", "            continue"),
        (
            "        full = complete and len(vals) == len(cascading_levels)\n",
            "        full = complete\n",
        ),
        (
            "        full = complete and len(vals) == len(cascading_levels)\n",
            "        full = True\n",
        ),
    ],
)
def test_planted_mean_mutant_is_caught(old, new, bend_side) -> None:
    cls = SimpleNamespace(
        _stamp_accel_mean=plant(cascade_stamps, old, new, "_stamp_accel_mean"),
        _stamp_zf_normalised_mean=plant(cascade_stamps, old, new, "_stamp_zf_normalised_mean"),
    )
    pairs = zip(MEANS, [tuple(x) for x in bend_side["mean"]], strict=True)
    assert caught(lambda c, cls: tuple(_py_mean(c, cls)), pairs, cls=cls)
