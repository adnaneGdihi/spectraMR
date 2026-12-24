"""The model input is the declared field, as the proven Bend model decides.

One law set (``verification/bend/execute/batch_field_selection``) proves
``read_batch_field`` read with one declared field, on a collated mapping and on the
TrainingBatch ``BatchAdapter.from_dict`` builds from it. Here the live reader and adapter
run on seeded mappings over the core keys, every ``COIL_MAP_ALIASES`` spelling and
metadata keys, and each answer is compared with the model's.
"""

from __future__ import annotations

import shutil

import batch_field_harness as h
import pytest
from batch_field_mutants import MUTANTS
from bend_toolchain import BEND_ROOT

from spectramr.core.coil_map_names import COIL_MAP_ALIASES

pytestmark = pytest.mark.formal

LAW_DIR = BEND_ROOT / "execute" / "batch_field_selection"


@pytest.fixture(scope="module")
def mappings() -> list[dict]:
    return h.mappings()


@pytest.fixture(scope="module")
def rows(mappings) -> list[tuple]:
    """The model's facts for every case, taken from the real adapter before any mutant."""
    return [h.facts(mappings[i], box, name) for box, name, i in h.cases()]


@pytest.fixture(scope="module")
def bend_side(rows, run_bend, tmp_path_factory) -> dict[tuple, tuple]:
    unique = sorted(set(rows))
    work = tmp_path_factory.mktemp("batch_field_selection")
    shutil.copy(LAW_DIR / "model.bend", work / "model.bend")
    (work / "cases.bend").write_text(h.bend_program(unique))
    proc = run_bend(work / "cases.bend")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return dict(zip(unique, h.decode_all(proc.stdout), strict=True))


def _disagreements(mappings, rows, bend_side) -> list[tuple]:
    bad = []
    for (box, name, i), row in zip(h.cases(), rows, strict=True):
        try:
            got = h.observe(mappings[i], box, name)
        except Exception as err:  # a mutant that crashes disagrees too
            got = (type(err).__name__,)
        if got != bend_side[row]:
            bad.append((row, got, bend_side[row]))
    return bad


def test_python_matches_the_proven_model(mappings, rows, bend_side) -> None:
    bad = _disagreements(mappings, rows, bend_side)
    assert not bad, f"{len(bad)} of {len(rows)} disagree: {bad[:5]}"


def test_cases_cover_every_route(rows, bend_side) -> None:
    fam = set(COIL_MAP_ALIASES)
    seen = set()
    for box, name, ps, ok in rows:
        out = bend_side[(box, name, ps, ok)]
        kind = "coil" if name in fam else "core" if name in h.CORE else "meta"
        seen.add((box, kind, out[0]))
        if out[0] == "Picked" and out[1] != name:
            seen.add((box, kind, "bound another spelling"))
    for box in h.BOXES:
        for kind in ("core", "meta", "coil"):
            assert {(box, kind, "Picked"), (box, kind, "Absent")} <= seen, (box, kind)
        assert (box, "coil", "bound another spelling") in seen, box
    # A refused container answers no field, on either side (owner decision 2026-11-22).
    assert {(b, k, "Refused") for b in h.BOXES for k in ("core", "meta", "coil")} <= seen
    assert len(rows) >= 5000


def test_the_coil_family_is_the_live_table() -> None:
    assert set(COIL_MAP_ALIASES) <= set(h.KEYS) and len(COIL_MAP_ALIASES) >= 2


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_python_mutant_is_caught(name, mappings, rows, bend_side, monkeypatch) -> None:
    owner, attr, make = MUTANTS[name]
    monkeypatch.setattr(owner, attr, make())
    assert _disagreements(mappings, rows, bend_side), f"{name} agrees with the proven model"
