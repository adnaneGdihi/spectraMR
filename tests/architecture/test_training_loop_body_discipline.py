"""Fitness function: no ungated host sync in the per-iteration body of the training loop (rule 9).

``test_training_loop_discipline`` covers the strategy hooks a step calls; this gate covers
the loop in ``pipelines/training/loop/`` that calls them, and the module-level helpers that loop reaches in any of those files. A ``.item()``, ``.cpu()``, ``.numpy()``, ``.tolist()``, ``.to("cpu")``,
``empty_cache()``, scalar cast or truth-forced tensor ``if`` is allowed only in a block that
does not run every step (log/eval/checkpoint interval, sanity mode, end of run); what counts
as gated, what is per-iteration and how a split of ``_execute_training_loop`` updates the
declared scope are in ``_loop_body_syncs``.

Ratcheted: ungated sites are baselined per (file, function, call) with a count that may only
fall. The planted violations are in
``tests/unit/architecture/test_training_loop_body_discipline_plants.py``.
"""

from __future__ import annotations

import ast

import pytest

from ._fitness_lib import SRC_ROOT, grown_measurements, load_baseline, ratchet, rel, stale_entries
from ._loop_body_syncs import (
    GATE_NAMES,
    baseline_entries,
    scan_sources,
)

pytestmark = pytest.mark.architecture

LOOP_PACKAGE = SRC_ROOT / "pipelines" / "training" / "loop"
LOOP_FALLBACK_FILE = LOOP_PACKAGE / "execute.py"
BASELINE = "training_loop_body_syncs.txt"
HEADER = "Ungated host syncs in the training-loop body (rule 9); counts may only fall"


#: The gated syncs the scanner sees today, as (call, gate) counts. A split moves them between
#: files and function names but must reproduce this multiset: a scanner that stops following
#: the code finds fewer, and an empty baseline cannot tell that from clean code.
KNOWN_GATED_SYNCS: dict[tuple[str, str], int] = {
    ("bool(<expr>)", "eval-interval"): 2,
    ("bool(<expr>)", "iteration-interval"): 1,
    ("float(<expr>)", "end-of-run"): 1,
    ("float(<expr>)", "eval-interval"): 2,
    ("float(<expr>)", "iteration-interval"): 1,
    ("int(<expr>)", "eval-interval"): 1,
    ("item()", "iteration-interval"): 1,
    ("item()", "sanity-mode"): 2,
}
#: Distinct loop-family functions the region calls that match no scanned file; it may only fall.
MAX_UNRESOLVED = 6


def _sources() -> dict[str, str]:
    files = [f for f in sorted(LOOP_PACKAGE.glob("*.py")) if f.is_file()]
    return {rel(f): f.read_text(encoding="utf-8") for f in files}


def _result():
    return scan_sources(_sources())


def _scan():
    return _result().findings


def test_no_new_ungated_sync_in_the_loop_body() -> None:
    findings = _scan()
    current = baseline_entries(findings, rel(LOOP_FALLBACK_FILE))
    new = ratchet(BASELINE, current, header=HEADER)
    grown = grown_measurements(load_baseline(BASELINE), current)
    ungated = [f for f in findings if f.gate is None]
    assert not new and not grown, (
        "A host sync runs on every training step. Move it under the log/eval interval, "
        "keep the value on the device, or batch it into host_logged_scalars (rule 9).\n"
        + "\n".join(
            f"  {f.scope}:{f.line}  {f.call}  via {' -> '.join(f.via) or '-'}" for f in ungated
        )
        + f"\nnew: {sorted(new)}\ngrown: {grown}"
    )


def test_loop_body_baseline_has_no_stale_entries() -> None:
    stale = stale_entries(BASELINE, baseline_entries(_scan(), rel(LOOP_FALLBACK_FILE)))
    assert not stale, f"fixed or moved; remove from baselines/{BASELINE}: {sorted(stale)}"


def test_the_declared_scope_is_the_real_loop() -> None:
    """Non-vacuity on the real tree: the region resolves and the scan sees syncs in it."""
    assert _scan(), "the per-iteration scan of the loop found nothing at all"


def test_the_scanner_still_sees_the_known_gated_syncs() -> None:
    """The gated syncs are the proof the scan still reaches the code that moved."""
    seen: dict[tuple[str, str], int] = {}
    for f in _scan():
        if f.gate is not None:
            seen[(f.call, f.gate)] = seen.get((f.call, f.gate), 0) + 1
    assert seen == KNOWN_GATED_SYNCS, (
        "the scan no longer reproduces the gated syncs it found before the split; a stage is "
        f"probably not followed.\nseen: {seen}\nunresolved: {_result().unresolved}"
    )


def test_unresolved_calls_into_the_loop_family_only_fall() -> None:
    names = {u.split(" ", 1)[1] for u in _result().unresolved}
    assert len(names) <= MAX_UNRESOLVED, f"calls the scan cannot follow grew: {sorted(names)}"


def test_every_gate_name_is_still_a_variable_of_the_loop() -> None:
    """A renamed gate variable must be renamed here too, not left to gate a stranger."""
    names = {n.id for fn in _result().followed for n in ast.walk(fn) if isinstance(n, ast.Name)}
    assert not set(GATE_NAMES) - names, sorted(set(GATE_NAMES) - names)
