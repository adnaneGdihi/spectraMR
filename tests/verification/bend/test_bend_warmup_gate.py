"""The warm-up gate and its refusals decide exactly what the proven Bend model decides.

One law set (``verification/bend/contribute/warmup_gate``) proves the weight readers
``BaseTrainingStrategy._get_loss_weight`` / ``_live_loss_weight`` over the table's
warm-up gate, and the two default-gated-objective refusals. Here the real readers and
refusals run on a seeded synthetic fact space and on every loadable inprogress arm's
real weight table at the window's edges, and each outcome is compared with the model's.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import warmup_gate_harness as h
from bend_toolchain import BEND_ROOT
from warmup_gate_mutants import MUTANTS

from spectramr.config.settings import TrainingSettings
from spectramr.models.losses.weights import LEGACY_WARMUP_LOSSES, build_loss_weight_table
from tests.utils.corpus import tracked_yamls

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "contribute" / "warmup_gate"
N_SYNTHETIC = 400
POOL = sorted({*LEGACY_WARMUP_LOSSES, "l2", "mse", "mae", "ssim", "hfen", "smooth_l1"})
#: Arms that fail to load only because an optional plugin is absent on this machine.
UNLOADABLE = ("PluginImportError",)
#: One value id per distinct float for the whole module, so a mutant's run reuses the ids.
VID = h.Vals()
NOWHERE_SCHEDULED = frozenset(f"synthetic-{i}" for i in range(4))


@pytest.fixture(scope="module")
def arms() -> list[tuple[str, object, object]]:
    rows, failed = [], []
    for p in tracked_yamls(h.REPO / "experiments" / "inprogress"):
        try:
            losses = TrainingSettings.from_yaml(p).losses
        except Exception as err:  # counted and asserted below, never skipped silently
            failed.append((str(p.relative_to(h.REPO)), type(err).__name__))
            continue
        rows.append((str(p.relative_to(h.REPO)), losses, build_loss_weight_table(losses)))
    assert all(kind in UNLOADABLE for _, kind in failed), failed
    assert len(failed) <= 20 and len(rows) >= 1000, (len(rows), failed[:5])
    return rows


@pytest.fixture(scope="module")
def synthetic() -> list[tuple[str, object, object]]:
    rng = random.Random(4)
    out = []
    for i in range(N_SYNTHETIC):
        losses = h.synthetic_losses(rng, POOL)
        out.append((f"synthetic-{i}", losses, build_loss_weight_table(losses)))
    # A closed window with nothing authored is unreachable through the validated schema
    # (writing warmup_iterations authors it), so config doubles carry that route.
    for i, (window, name) in enumerate([(0, "l1"), (5, "l1"), (0, "perceptual"), (5, "l2")]):
        losses = SimpleNamespace(
            image_losses=[{"name": name, "weight": 1.0}],
            reconstruction=SimpleNamespace(warmup_iterations=window, warmup_losses=None),
        )
        out.append((f"double-{i}", losses, build_loss_weight_table(losses)))
    return out


def _schedules(table, rng: random.Random, source: str) -> list[dict[str, float]]:
    # A schedule on an undeclared name supersedes the refusal in both readers. A few tables
    # carry it: one per table would overflow the single cases.bend literal.
    nowhere = [{h.NOWHERE: rng.choice(h.WEIGHTS)}] if source in NOWHERE_SCHEDULED else []
    names = sorted(table)
    if not names:
        return [{}, *nowhere]
    return [{}, {rng.choice(names): rng.choice(h.WEIGHTS)}, *nowhere]


def _python_side(arms, synthetic) -> list[tuple[str, tuple, int]]:
    rng, vid, out = random.Random(0), VID, []
    for source, losses, table in [*synthetic, *arms]:
        names = sorted({*table, *LEGACY_WARMUP_LOSSES, "ssim", h.NOWHERE})
        for row, code in h.weight_cases(table, losses, names, _schedules(table, rng, source), vid):
            out.append((source, row, code))
        out.append((source, h.stage_row(losses, table), h.observe_stage(losses, table)))
        if (row := h.vae_row(losses, table)) is not None:
            out.append((source, ("vae", *row), h.observe_vae(losses)))
    return out


@pytest.fixture(scope="module")
def python_side(arms, synthetic):
    return _python_side(arms, synthetic)


def _model_row(row: tuple) -> tuple:
    return row[1:] if row[0] == "vae" else row


@pytest.fixture(scope="module")
def bend_side(python_side, run_bend, tmp_path_factory) -> dict[tuple, int]:
    rows = sorted({_model_row(r) for _, r, _ in python_side}, key=repr)
    work: Path = tmp_path_factory.mktemp("warmup_gate")
    shutil.copy(LAW_DIR / "model.bend", work / "model.bend")
    (work / "cases.bend").write_text(h.bend_cases(rows))
    proc = run_bend(work / "cases.bend")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    codes = json.loads(proc.stdout.strip().splitlines()[-1])
    return dict(zip(rows, codes, strict=True))


def _all_disagreements(python_side, bend_side) -> list[tuple]:
    return [(s, r, c, bend_side[_model_row(r)]) for s, r, c in python_side
            if c != bend_side[_model_row(r)]]  # fmt: skip


def _loss_free(arms) -> frozenset[str]:
    return frozenset(a for a, losses, _ in arms if losses is None)


def _disagreements(python_side, bend_side, arms) -> list[tuple]:
    return _all_disagreements(python_side, bend_side)


def test_python_matches_the_proven_model(python_side, bend_side, arms) -> None:
    bad = _disagreements(python_side, bend_side, arms)
    assert not bad, f"{len(bad)} of {len(python_side)} disagree: {bad[:5]}"


def test_a_loss_free_arm_holds_the_default_set_like_an_empty_losses_block(
    python_side, bend_side, arms
) -> None:
    """B4-1: no losses block and an empty one resolve identically, so the model agrees on both."""
    free = _loss_free(arms)
    assert free, "no loss-free arm in the corpus"
    assert not [b for b in _all_disagreements(python_side, bend_side) if b[0] in free]


def test_every_arm_is_judged(arms, python_side) -> None:
    judged = {s for s, r, _ in python_side if r[0] == "r"}
    assert {a for a, _, _ in arms} <= judged


def test_cases_cover_every_route(python_side) -> None:
    weights = [(r, c) for _, r, c in python_side if r[0] == "w"]
    codes = {min(c, h.NO_WEIGHT + 1) for _, c in weights}
    assert codes == {h.NEEDS_ITERATION, h.RAISE, h.NO_WEIGHT, h.NO_WEIGHT + 1}, codes
    gated_declared = [(r, c) for r, c in weights
                      if r[7][0] == "Declared" and r[7][1] and r[7][2] and r[6] is None
                      and (r[5] if r[5] is not None else r[4]) and r[3] > 0 and r[2] is not None]  # fmt: skip
    held = {(r[1], r[2] < r[3], c == h.NO_WEIGHT) for r, c in gated_declared}
    for call in ("Get", "Live"):
        assert {(call, True, True), (call, False, False)} <= held, (call, held)
    assert any(r[2] == r[3] for r, _ in gated_declared), "no case at the warm-up end itself"
    kinds = {(r[7][0], r[5] is None, r[6] is None) for r, _ in weights}
    assert {("Declared", True, True), ("Declared", False, True), ("SchemaDefault", True, True),
            ("Nowhere", True, True), ("Declared", True, False)} <= kinds  # fmt: skip
    # An undeclared name: both readers refuse it, and a schedule on it supersedes the refusal.
    nowhere = {(r[1], r[6] is None, c == h.RAISE) for r, c in weights
               if r[7][0] == "Nowhere" and r[2] is not None}  # fmt: skip
    assert {("Get", True, True), ("Live", True, True),
            ("Get", False, False), ("Live", False, False)} <= nowhere, nowhere  # fmt: skip
    # A schema default: the static reader applies it, the live reader refuses it unwritten.
    schema = {(r[1], c == h.RAISE) for r, c in weights
              if r[7][0] == "SchemaDefault" and r[6] is None and r[2] is not None}  # fmt: skip
    assert schema == {("Get", False), ("Live", True)}, schema
    stage = {(r[1], c) for _, r, c in python_side if r[0] == "r"}
    assert stage >= {(False, h.REFUSE), (False, h.ADMIT), (True, h.ADMIT)}, stage
    vae = {c for _, r, c in python_side if r[0] == "vae"}
    assert vae == {h.REFUSE, h.ADMIT}, vae
    # An authored arm whose live terms are all gated in an open window: only authorship admits it.
    assert any(r[0] == "r" and r[1] and r[2] > 0 and r[3] and all(g for lv, g in r[3] if lv)
               and any(lv for lv, _ in r[3]) for _, r, _ in python_side)  # fmt: skip


def test_the_strategy_reader_refuses_without_iteration(python_side) -> None:
    """Intent (d): no default iteration. Every iteration-less read refuses."""
    missing = [c for _, r, c in python_side if r[0] == "w" and r[2] is None]
    assert missing and set(missing) == {h.NEEDS_ITERATION}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutant_is_caught(name, arms, synthetic, bend_side, monkeypatch) -> None:
    target, attr, replacement = MUTANTS[name]
    monkeypatch.setattr(target, attr, replacement)
    side = _python_side(arms, synthetic)
    unseen = {_model_row(r) for _, r, _ in side} - set(bend_side)
    assert not unseen, f"{name} produced facts the model was not run on"
    assert _disagreements(side, bend_side, arms), (
        f"{name} agrees with the proven model on every case"
    )


def test_inline_warmup_ramps_are_declared_and_obey_the_central_gate() -> None:
    """B4-5: a ramp the table's gate cannot express is declared; its term is still gated."""
    from spectramr.infrastructure.training.loop_state import LoopState
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
    from spectramr.infrastructure.training.strategies.geomamba_ulf_strategy import (
        GeoMambaULFStrategy,
    )
    from spectramr.infrastructure.training.strategies.pinn_strategy import (
        ConcretePINNSensitivityStrategy,
    )
    from spectramr.infrastructure.training.strategies.recoverability_vib_strategy import (
        RecoverabilityVIBStrategy,
    )
    from tests.utils.weight_table_stub import weight_table

    assert BaseTrainingStrategy.inline_warmup_ramps == {}
    assert set(GeoMambaULFStrategy.inline_warmup_ramps) == {"cubical_ph_w2", "beltrami_diagnostic"}
    assert set(RecoverabilityVIBStrategy.inline_warmup_ramps) == {"vib_beta"}
    assert set(ConcretePINNSensitivityStrategy.inline_warmup_ramps) == {"helmholtz_pde"}
    s = object.__new__(GeoMambaULFStrategy)
    s._loss_weight_table = weight_table({"cubical_ph_w2": 2.0}, window=10, gated=["cubical_ph_w2"])
    s.loop_state = LoopState(iteration=3)
    assert s._live_loss_weight("cubical_ph_w2") == 0.0
    s.loop_state = LoopState(iteration=10)
    assert s._live_loss_weight("cubical_ph_w2") == 2.0
