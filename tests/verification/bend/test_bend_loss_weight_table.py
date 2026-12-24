"""The loss-weight table and the pre-DC partition decide as the proven Bend model does.

One law set (``verification/bend/contribute/loss_weight_table``) proves the per-name
decision of ``build_loss_weight_table`` with ``is_active`` as "built", the warm-up gate's
membership, and ``pre_dc_weights`` per bin. The table cases are real ``LossConfigSchema``
blocks whose names are drawn over registry names and aliases and canonicalised by the
live ``canonical_loss_name``; the partition cases are small planes run through the real
function. Its LAWS.bend awaits owner sign-off; the model and this differential do not.
"""

from __future__ import annotations

import functools
import itertools
import random
from collections.abc import Callable
from typing import Any

import pytest
import torch
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, bend_bool, cases_program, plant

from spectramr.config.schemas.loss import LossConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses import pre_dc_partition, weights
from spectramr.models.losses.reporting import is_active

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "contribute" / "loss_weight_table" / "model.bend"
N_TABLE, N_PLANES = 160, 120
POOL = (0.0, 0.5, 1.0)  # a weight's agreement class is its index here
LAMBDAS = {
    "lambda_l1": "l1",
    "lambda_l2": "l2",
    "lambda_ssim": "ssim",
    "lambda_complex_l1": "complex_l1",
    "lambda_pre_dc_kspace": "pre_dc_kspace",
    "lambda_pre_dc_acquired": "pre_dc_acquired",
}
FLAGS = {
    "enable_l1": "l1",
    "enable_l2": "l2",
    "enable_ssim": "ssim",
    "enable_complex_l1": "complex_l1",
}
ENTRY_NAMES = ("l1", "mae", "l2", "mse", "ssim", "complex_l1", "ComplexL1Loss")
WARMUP_NAMES = ("l1", "ssim", "perceptual", "complex_l1")
RAISE = "raise"

Table = tuple[dict[str, float], frozenset[str], list[tuple[str, str, float, bool]], Any]


@functools.cache
def _ids() -> dict[str, int]:
    names = set(LAMBDAS.values()) | set(weights.LEGACY_WARMUP_LOSSES) | set(WARMUP_NAMES)
    names |= {weights.canonical_loss_name(n) for n in ENTRY_NAMES}
    return {n: i for i, n in enumerate(sorted(names))}


def _table_cases(seed: int = 0) -> list[Table]:
    rng = random.Random(seed)
    out: list[Table] = []
    for _ in range(N_TABLE):
        lambdas = {f: rng.choice(POOL) for f in rng.sample(sorted(LAMBDAS), rng.randint(0, 3))}
        flags = frozenset(rng.sample(sorted(FLAGS), rng.randint(0, 1)))
        entries = [
            (
                rng.choice(("image_losses", "kspace_losses")),
                rng.choice(ENTRY_NAMES),
                rng.choice(POOL),
                rng.random() < 0.75,
            )
            for _ in range(rng.randint(0, 3))
        ]
        warmup = rng.choice((None, None, [], rng.sample(WARMUP_NAMES, rng.randint(1, 2))))
        out.append((lambdas, flags, entries, warmup))
    return out


def _schema(case: Table) -> LossConfigSchema:
    lambdas, flags, entries, warmup = case
    recon: dict[str, Any] = dict(lambdas) | dict.fromkeys(flags, False)
    if warmup is not None:
        recon["warmup_losses"] = warmup
    lists: dict[str, list] = {"image_losses": [], "kspace_losses": []}
    for lst, name, w, on in entries:
        lists[lst].append({"name": name, "weight": w, "enabled": on})
    return LossConfigSchema(policy={"output_domain": "kspace"}, reconstruction=recon, **lists)


def _python_table(case: Table, build: Callable[..., Any] = weights.build_loss_weight_table):
    try:
        table = build(_schema(case))
    except ConfigurationError:
        return RAISE
    row = []
    for name in sorted(_ids()):
        spec = table.get(name)
        gated = 10000 if name in table.warmup_losses else 0
        if spec is None:
            row.append(gated)
            continue
        w = POOL.index(spec.weight)
        row.append(gated + 2000 + 100 * w + 10 * int(spec.enabled) + int(is_active(spec)))
    return row


def _decls(case: Table, name: str) -> str:
    lambdas, _, entries, _ = case
    ds = [(POOL.index(v), True) for f, v in lambdas.items() if LAMBDAS[f] == name]
    ds += [(POOL.index(w), on) for _, n, w, on in entries if weights.canonical_loss_name(n) == name]
    return "[" + ", ".join(f"M.Decl{{{v}, {bend_bool(on)}}}" for v, on in ds) + "]"


def _table_program(cases: list[Table]) -> str:
    ids = _ids()
    dflt = "[" + ", ".join(str(ids[n]) for n in sorted(weights.LEGACY_WARMUP_LOSSES)) + "]"
    calls = []
    for case in cases:
        _, flags, _, warmup = case
        given = (
            "M.Default{}"
            if warmup is None
            else "M.Given{["
            + ", ".join(str(ids[weights.canonical_loss_name(n)]) for n in warmup)
            + "]}"
        )
        flagged = {FLAGS[f] for f in flags}
        for name in sorted(ids):
            calls.append(
                f"row({_decls(case, name)}, {bend_bool(name in flagged)}, {given}, {dflt}, {ids[name]})"
            )
    return cases_program(calls, defs=_TABLE_DEFS)


_TABLE_DEFS = (
    "def bit(b: Bool) -> U32:\n  match b:\n    case True{}:\n      1\n    case False{}:\n      0\n\n"
    "def kind(s: M.Spec) -> U32:\n  match s:\n    case M.Absent{}:\n      0\n"
    "    case M.Conflict{}:\n      1000\n    case M.Entry{+w, +e, +b}:\n"
    "      (((2000 + (w * 100)) + (bit(e) * 10)) + bit(b) : U32)\n\n"
    "def row(+ds: +List<M.Decl>, +f: Bool, c: M.Warmup, +d: +List<U32>, +n: U32) -> U32:\n"
    "  (kind(M.resolve(ds, f)) + (bit(M.gate(c, d, n)) * 10000) : U32)\n"
)


def _bend_rows(flat: list[int]) -> list[Any]:
    """Per case: RAISE when any name conflicts (the table refuses), else the per-name codes."""
    k = len(_ids())
    rows = [flat[i : i + k] for i in range(0, len(flat), k)]
    return [RAISE if any(c % 10000 // 1000 == 1 for c in r) else r for r in rows]


@pytest.fixture(scope="module")
def table_side(bend_cases) -> list[Any]:
    return _bend_rows(bend_cases("loss_weight_table", _table_program(_table_cases()), model=MODEL))


def test_the_table_matches_the_proven_model(table_side) -> None:
    assert_agrees(_table_cases(), _python_table, table_side, show=3)


def test_table_cases_cover_every_route(table_side) -> None:
    codes = {c for row in table_side if row != RAISE for c in row}
    routes = {RAISE if row == RAISE else "table" for row in table_side}
    routes |= {"absent" for c in codes if c % 10000 == 0}
    routes |= {"built" for c in codes if c % 100 == 11}
    routes |= {"zero_unbuilt" for c in codes if c % 10000 == 2010}
    routes |= {"disabled" for c in codes if c % 100 == 0 and c % 10000 >= 2000}
    routes |= {"gated" for c in codes if c >= 10000} | {"open" for c in codes if c < 10000}
    assert_covers(
        routes, {RAISE, "table", "absent", "built", "zero_unbuilt", "disabled", "gated", "open"}
    )
    warmups = {repr(w)[:2] for *_, w in _table_cases()}
    assert_covers(warmups, {"No", "[]", "['"}, "warm-up declaration")


_PY_TABLE_MUTANTS = {
    "conflict_picks_the_first": (
        "if len(values) > 1 and not _agree(values):",
        "if False:",
    ),
    "disabled_entry_counted": (
        "enabled = all(en for _, _, en in lst) if lst else True",
        "enabled = True",
    ),
    "disable_flag_ignored": (
        "for name, flag_source in disabled.items():",
        "for name, flag_source in {}.items():",
    ),
    "empty_warmup_reads_as_absent": (
        "LEGACY_WARMUP_LOSSES if configured_warmup is None else configured_warmup",
        "LEGACY_WARMUP_LOSSES if not configured_warmup else configured_warmup",
    ),
}


@pytest.mark.parametrize("name", sorted(_PY_TABLE_MUTANTS))
def test_planted_table_mutation_is_caught(name, table_side) -> None:
    old, new = _PY_TABLE_MUTANTS[name]
    build = plant(weights, old, new, "build_loss_weight_table")
    assert [_python_table(c, build) for c in _table_cases()] != table_side


# ---- the pre-DC partition, per bin of a 2 x 3 plane -----------------------------------

Plane = tuple[list[int] | None, list[int] | None, bool, bool]


def _plane_cases(seed: int = 1) -> list[Plane]:
    rng = random.Random(seed)
    bits = lambda: [rng.random() < 0.6 for _ in range(6)]  # noqa: E731
    out: list[Plane] = []
    for null_on, rung_on in itertools.product((True, False), repeat=2):
        out.append(([1] * 6, [1] * 6, null_on, rung_on))  # the t = 0 rung on full data
        out.append(([1, 1, 0, 1, 1, 0], [1, 1, 0, 1, 1, 0], null_on, rung_on))  # padded
        out.append(([1] * 6, [1, 1, 0, 1, 1, 0], null_on, rung_on))  # a mask past the support
    for _ in range(N_PLANES):
        mask = None if rng.random() < 0.15 else [int(b) for b in bits()]
        support = None if rng.random() < 0.25 else [int(b) for b in bits()]
        out.append((mask, support, rng.random() < 0.7, rng.random() < 0.6))
    return out


def _python_plane(
    case: Plane, fn: Callable[..., Any] = pre_dc_partition.pre_dc_weights
) -> list[int]:
    mask, support, null_on, rung_on = case
    ref = torch.zeros(1, 2, 2, 3)
    m = None if mask is None else torch.tensor(mask, dtype=torch.float32).view(1, 1, 2, 3)
    a = None if support is None else torch.tensor(support, dtype=torch.float32).view(1, 1, 2, 3)
    null, rung = fn(m, ref, a, null_band_on=null_on, rung_on=rung_on)
    zero = torch.zeros(1, 1, 2, 3)
    n = (zero if null is None else null.expand_as(zero)).flatten() > 0
    r = (zero if rung is None else rung.expand_as(zero)).flatten() > 0
    return [2 * int(x) + int(y) for x, y in zip(n.tolist(), r.tolist(), strict=True)]


def _plane_program(cases: list[Plane]) -> str:
    calls = []
    for mask, support, null_on, rung_on in cases:
        a = support or [1] * 6
        known = mask is not None
        m = mask or [0] * 6
        empty = known and not any(a[i] and not m[i] for i in range(6))
        for i in range(6):
            args = [null_on, known, empty, rung_on, bool(m[i]), bool(a[i])]
            calls.append("pd(" + ", ".join(bend_bool(x) for x in args) + ")")
    defs = (
        "def bit(b: Bool) -> U32:\n  match b:\n    case True{}:\n      1\n    case False{}:\n      0\n\n"
        "def pd(+no: Bool, +kn: Bool, +em: Bool, +ro: Bool, +m: Bool, +a: Bool) -> U32:\n"
        "  ((bit(M.null_w(no, kn, em, ro, m, a)) * 2) + bit(M.rung_w(ro, kn, m, a)) : U32)\n"
    )
    return cases_program(calls, defs=defs)


@pytest.fixture(scope="module")
def plane_side(bend_cases) -> list[list[int]]:
    flat = bend_cases("pre_dc_partition", _plane_program(_plane_cases()), model=MODEL)
    return [flat[i : i + 6] for i in range(0, len(flat), 6)]


def test_the_partition_matches_the_proven_model(plane_side) -> None:
    assert_agrees(_plane_cases(), _python_plane, plane_side, show=3)


def test_plane_cases_cover_every_route(plane_side) -> None:
    assert_covers({c for row in plane_side for c in row}, {0, 1, 2}, "bin weight")
    routes = set()
    for (mask, support, null_on, rung_on), row in zip(_plane_cases(), plane_side, strict=True):
        a = support or [1] * 6
        if mask is None:
            routes.add("unknown_mask")
        elif not any(a[i] and not mask[i] for i in range(6)):
            routes.add("full_rung_with_rung_term" if rung_on else "full_rung_fallback")
        if null_on and 2 in row:
            routes.add("null_band")
        if not null_on and not rung_on:
            routes.add("both_off")
    assert_covers(
        routes,
        {"unknown_mask", "full_rung_with_rung_term", "full_rung_fallback", "null_band", "both_off"},
    )


_PY_PLANE_MUTANTS = {
    "rung_weight_unclipped": (
        "rung = None if not rung_on or m is None else m * a",
        "rung = None if not rung_on or m is None else m",
    ),
    "unknown_mask_scores_the_plane": (
        "        return a, rung",
        "        return torch.ones_like(a), rung",
    ),
    "fallback_ignores_the_rung_term": ("    if rung is None:", "    if True:"),
    "null_band_unclipped": ("null = (1.0 - m) * a", "null = (1.0 - m) + 0 * a"),
}


@pytest.mark.parametrize("name", sorted(_PY_PLANE_MUTANTS))
def test_planted_partition_mutation_is_caught(name, plane_side) -> None:
    old, new = _PY_PLANE_MUTANTS[name]
    fn = plant(pre_dc_partition, old, new, "pre_dc_weights")
    assert [_python_plane(c, fn) for c in _plane_cases()] != plane_side
