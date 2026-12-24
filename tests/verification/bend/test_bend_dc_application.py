"""A strategy applies DC as declared, against the measurement and the acquired mask, as the
proven Bend model decides.

One law set (``verification/bend/execute/dc_application``) proves the reconstruction
family's per-batch DC gate. Here each class in ``STRATEGY_CLASS_PATHS`` whose MRO reaches
that gate runs its own phase functions on a stub over the finite fact space, and each
answer is compared with the model's; every other class is inventoried as unverified.
"""

from __future__ import annotations

import shutil

import dc_application_harness as h
import pytest
from bend_toolchain import BEND_ROOT
from dc_application_mutants import MUTANTS

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "execute" / "dc_application"


@pytest.fixture(scope="module")
def cases() -> list[h.Case]:
    return h.cases()


@pytest.fixture(scope="module")
def bend_side(cases, run_bend, tmp_path_factory) -> dict[h.Facts, h.Outcome]:
    unique = sorted({h.facts(c) for c in cases})
    work = tmp_path_factory.mktemp("dc_application")
    shutil.copy(LAW_DIR / "model.bend", work / "model.bend")
    (work / "cases.bend").write_text(h.bend_program(unique))
    proc = run_bend(work / "cases.bend")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return dict(zip(unique, h.decode_all(proc.stdout), strict=True))


def _disagreements(cases, bend_side) -> list[tuple]:
    bad = []
    for case in cases:
        try:
            got = h.observe(case)
        except Exception as err:  # a mutant that crashes disagrees too
            got = (type(err).__name__,)
        if got != bend_side[h.facts(case)]:
            bad.append((case, got, bend_side[h.facts(case)]))
    return bad


def test_python_matches_the_proven_model(cases, bend_side) -> None:
    bad = _disagreements(cases, bend_side)
    assert not bad, f"{len(bad)} of {len(cases)} disagree: {bad[:5]}"


def test_cases_cover_every_route(cases, bend_side) -> None:
    seen = {(c[3], bend_side[h.facts(c)], c[1]) for c in cases}
    for phase in h.PHASES:
        for src in ("Measured", "ModelInput"):
            assert (phase, ("Apply", src, "Acquired"), True) in seen, (phase, src)
        assert (phase, ("Refuse",), True) in seen
        assert (phase, ("Skip",), False) in seen
    assert len(cases) >= 8000


def test_every_class_has_one_verdict() -> None:
    """Proven on the gate, or unverified with the reason; the unverified set only shrinks."""
    verdicts = {n: h.route(c) for n, c in h.classes().items()}
    unverified = sorted(n for n, why in verdicts.items() if why is not None)
    assert "ReconstructionTrainingStrategy" in h.gate_classes()
    assert len(unverified) <= h.UNVERIFIED_CEILING, len(unverified)
    assert len(verdicts) == len(unverified) + len(h.gate_classes())


def test_the_reference_is_never_the_measurement(cases) -> None:
    assert all(o[:2] != ("Apply", "Reference") for o in map(h.observe, cases))


def test_a_declared_consumed_dc_is_never_skipped(cases) -> None:
    on = [c for c in cases if c[1] and c[2]]
    assert all(h.observe(c) != ("Skip",) for c in on)


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutant_is_caught(name, cases, bend_side, monkeypatch) -> None:
    MUTANTS[name](monkeypatch)
    assert _disagreements(cases, bend_side), f"{name} agrees with the proven model"
