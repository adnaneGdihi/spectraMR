"""Checkpoint selection decides as the proven model of ``measure/selection_admissibility``.

Seeded metric dicts go through the real ``apply_selection_rule`` with a real
``ValidationSelectionConfigSchema``. Each value is drawn from its class (absent, NaN, +inf,
-inf, at or under the limit, above it), so every route is reached. The guard-rung check
and the cascade-mean stampers are in test_bend_selection_stamps.py.
"""

from __future__ import annotations

import math
import random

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
from spectramr.infrastructure.training.strategies import selection_rules
from spectramr.infrastructure.training.strategies.selection_rules import (
    SNR_GUARD_MIN,
    apply_selection_rule,
)

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "measure" / "selection_admissibility" / "model.bend"
LADDER = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 32.0)
TERMS = ("Missing", "NonFinite", "Within", "Over")
SNRS = ("SnrMissing", "SnrNonFinite", "Below", "Guarded")
RINGS = ("mid1", "mid2", "high")
OUT = {
    "nothing": 0,
    "refused": 1,
    "none": 2,
    "none_t": 3,
    "inf": 4,
    "inf_t": 5,
    "fin": 6,
    "fin_t": 7,
}
_ENC = """def bit(t: Bool, f: U32, s: U32) -> U32:
  match t:
    case True{}:
      s
    case False{}:
      f

def enc(o: M.Out) -> U32:
  match o:
    case M.Nothing{}:
      0
    case M.Refused{}:
      1
    case M.Stamped{c, t}:
      match c:
        case M.NoComposite{}:
          bit(t, 2, 3)
        case M.Infinite{}:
          bit(t, 4, 5)
        case M.Finite{}:
          bit(t, 6, 7)

def venc(v: M.Verdict) -> U32:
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


def _value(cls: str, limit: float, rng: random.Random) -> float | None:
    return {
        "Missing": None,
        "NonFinite": rng.choice([math.nan, math.inf, -math.inf]),
        "Within": rng.choice([limit, limit - 0.1, 0.0]),
        "Over": limit + rng.choice([0.01, 0.3]),
    }[cls]


def _snr(cls: str, rng: random.Random) -> float | None:
    return {
        "SnrMissing": None,
        "SnrNonFinite": rng.choice([math.nan, math.inf]),
        "Below": rng.choice([SNR_GUARD_MIN - 0.001, 0.0]),
        "Guarded": rng.choice([SNR_GUARD_MIN, 50.0]),
    }[cls]


def _apply_cases(n: int = 900, seed: int = 4080) -> list[dict]:
    rng = random.Random(seed)
    cfg_default = ValidationSelectionConfigSchema()
    cases = []
    for i in range(n):
        # The first 16 isolate one ring class each on an otherwise clean 8x rung.
        forced = (SNRS[i // 4], TERMS[i % 4]) if i < 16 else None
        rule = rng.choice(["none", "guarded_ring_fidelity", "guarded_hfen_vs_zf"])
        rungs = rng.sample(LADDER, rng.choice([1, 1, 2, 3]))
        if forced:
            rule, rungs = "guarded_hfen_vs_zf", [8.0]
        cfg = ValidationSelectionConfigSchema(
            rule=rule, guard_accelerations=rungs, penalty=rng.choice([10.0, 0.0])
        )
        complete = rng.random() < 0.5
        suffix, other = ("_mean", "_mean_partial") if complete else ("_mean_partial", "_mean")
        # Mostly clean guards so the composite routes are reached, with one class drawn freely.
        bias = rng.random() < 0.6

        def pick(xs: tuple[str, ...], bias: bool = bias) -> str:
            return "Within" if bias and rng.random() < 0.85 else rng.choice(xs)

        rows, metrics = [], {}
        for level in cfg.guard_accelerations:
            tag = selection_rules._rung_tag(level)
            fab, nse = pick(TERMS), pick(TERMS)
            rings = [
                ("Guarded" if bias and rng.random() < 0.85 else rng.choice(SNRS), pick(TERMS))
                for _ in RINGS
            ]
            if forced:
                fab, nse, rings = "Within", "Within", [("Guarded", "Within")] * 2 + [forced]
            rows.append((fab, nse, rings))
            for key, cls, lim in (
                (f"val_fabrication_excess_{tag}", fab, cfg.fabrication_max),
                (f"val_nse_hall_{tag}", nse, cfg.nse_hall_max),
            ):
                if (v := _value(cls, lim, rng)) is not None:
                    metrics[key] = v
            for ring, (s, r) in zip(RINGS, rings, strict=True):
                if (v := _snr(s, rng)) is not None:
                    metrics[f"val_ring_target_snr_{ring}_{tag}"] = v
                if (v := _value(r, cfg.power_ratio_max, rng)) is not None:
                    metrics[f"val_ring_power_ratio_{ring}_{tag}"] = v
        m1, m2, hf = (rng.random() < 0.75 or bool(forced) for _ in range(3))
        for present, ring in ((m1, "mid1"), (m2, "mid2")):
            # A ring stamped only under the other suffix is absent for this pass.
            key = f"val_ring_nrmse_{ring}_vs_zf{suffix if present else other}"
            metrics[key] = 0.5
        if hf:
            metrics[f"val_hfen_vs_zf{suffix}"] = 0.7
        cases.append(
            {
                "rule": rule,
                "cfg": cfg,
                "metrics": metrics,
                "complete": complete,
                "rows": rows,
                "m1": m1,
                "m2": m2,
                "hf": hf,
                "i": i,
            }
        )
    assert cfg_default.guard_accelerations == [8.0]
    return cases


CASES = _apply_cases()


def _py_apply(case: dict, apply=apply_selection_rule) -> int:
    try:
        out = apply(case["rule"], case["metrics"], case["cfg"], complete=case["complete"])
    except ValueError:
        return OUT["refused"]
    if not out:
        return OUT["nothing"]
    tripped = out["val_selection_guard_tripped"] == 1.0
    keys = [k for k in out if k.startswith("val_guarded_")]
    if not keys:
        return OUT["none_t" if tripped else "none"]
    value = out[keys[0]]
    if math.isnan(value):
        return -1
    return OUT[("inf" if math.isinf(value) else "fin") + ("_t" if tripped else "")]


def _bend_rule(case: dict) -> str:
    ring = lambda s, r: f"M.Ring{{M.{s}{{}}, M.{r}{{}}}}"  # noqa: E731
    rungs = ", ".join(
        f"M.Rung{{M.{f}{{}}, M.{n}{{}}, {', '.join(ring(s, r) for s, r in rings)}}}"
        for f, n, rings in case["rows"]
    )
    rule = {
        "none": "M.NoRule{}",
        "guarded_ring_fidelity": f"M.RingFidelity{{{bend_bool(case['m1'])}, {bend_bool(case['m2'])}}}",
        "guarded_hfen_vs_zf": f"M.HfenVsZf{{{bend_bool(case['hf'])}}}",
    }[case["rule"]]
    return f"enc(M.apply({rule}, [{rungs}]))"


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> dict[str, list]:
    calls = [_bend_rule(c) for c in CASES]
    return {
        "apply": bend_cases("selection_admissibility", cases_program(calls, defs=_ENC), model=MODEL)
    }


def test_apply_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, _py_apply, bend_side["apply"])


def test_cases_cover_every_route(bend_side) -> None:
    # An infinite composite is always tripped, so "inf" untripped has no input.
    assert_covers(bend_side["apply"], set(OUT.values()) - {OUT["inf"]}, "selection outcome")
    seen = {(s, r) for c in CASES for _, _, rings in c["rows"] for s, r in rings}
    assert_covers(seen, [(s, r) for s in SNRS for r in TERMS], "ring class")


_SEL = [
    (
        "    return _excess(float(metrics[ratio_key]), limit, ratio_key)",
        "    r = float(metrics[ratio_key])\n    return 0.0 if not math.isfinite(r) else _excess(r, limit, ratio_key)",
    ),
    ("    if len(ring_errors) < len(keys):", "    if False:"),
    ("            _excess(None, limit, key)", "            return 0.0"),
    (
        "    if not math.isfinite(snr):\n        return math.inf",
        "    if not math.isfinite(snr):\n        return 0.0",
    ),
    ("        return math.inf  # an unmeasurable", "        return 0.0  # an unmeasurable"),
    ("    if snr < SNR_GUARD_MIN:", "    if False:"),
    ("if math.isfinite(excess) else math.inf", "if True else math.inf"),
    ("        for ring in _RINGS:", "        for ring in _RINGS[:2]:"),
]


@pytest.mark.parametrize("old,new", _SEL, ids=[f"sel{i}" for i in range(len(_SEL))])
def test_planted_rule_mutant_is_caught(old, new, bend_side) -> None:
    apply = plant(selection_rules, old, new, "apply_selection_rule")
    assert caught(_py_apply, zip(CASES, bend_side["apply"], strict=True), apply=apply)
