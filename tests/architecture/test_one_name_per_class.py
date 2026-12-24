"""Fitness function: one name per class -- no new alias, second name or substitution.

Owner directive (2026-11-18): every name a config can declare points at the one class
that will be built; no renaming, no substitution, no fallback. Today's tree is far from
that, so this is a ratchet over the debt, one baseline line per membership:

(a) alias spellings -- literal ``*alias*`` tables (AST) and the decorator-filled
    ``_aliases`` of the loss, metric and sampler registries (live);
(b) many-to-one -- several names resolving to the same object, by identity, on every
    live registry (models, factory buckets, strategies, losses, metrics, optimizers,
    schedulers, sampling patterns, degradations, datasets and the rest);
(c) model names whose factory class is not the class MODEL_REGISTRY reports;
(d) factory-only and registry-only model names, and special-handler side paths;
(e) folds -- ``.lower()``/``.strip()``/``.replace()``... inside the listed resolvers,
    which make every casing of a name a second name.

A new entry of any kind fails. Fixing debt removes lines with
``SPECTRAMR_UPDATE_ARCH_BASELINE=1``, which only ever shrinks the file (``_name_ratchet``).
Nothing is instantiated: classes are read from the populated registries. The planted
violations live in ``tests/unit/architecture/test_one_name_per_class_plants.py``.
"""

from __future__ import annotations

import pytest

from . import _name_ratchet, _name_surfaces_live, _name_surfaces_static
from ._fitness_lib import BASELINE_DIR, REPO_ROOT, SRC_ROOT

pytestmark = pytest.mark.architecture

BASELINE = BASELINE_DIR / "one_name_per_class.txt"
HEADER = (
    "One name per class: alias spellings, many-to-one names, factory/registry divergence "
    "and name folds. Shrink-only -- see tests/architecture/test_one_name_per_class.py"
)


def current_entries() -> set[str]:
    """Every entry the gate measures on the tree as it stands."""
    entries = _name_surfaces_static.scan_alias_tables(SRC_ROOT, REPO_ROOT)
    entries |= _name_surfaces_static.scan_name_folds(SRC_ROOT)
    entries |= _name_surfaces_live.live_entries(_name_surfaces_live.live_inputs())
    return entries


@pytest.fixture(scope="module")
def current() -> set[str]:
    return current_entries()


def test_no_new_name_for_an_existing_class(current: set[str]) -> None:
    new = _name_ratchet.check(BASELINE, current, HEADER)
    assert not new, (
        f"{len(new)} new name(s) for an existing class, or a new name fold. Give the class "
        "one name and migrate the callers; do not add an alias, a second registration or a "
        "case fold. A baseline update cannot admit these:\n  " + "\n  ".join(sorted(new))
    )


def test_baseline_has_no_stale_entries(current: set[str]) -> None:
    """A removed alias leaves the baseline in the same change, or it pre-exempts its return."""
    stale = _name_ratchet.load(BASELINE) - current
    assert not stale, (
        f"{len(stale)} baseline entr(ies) no longer occur -- shrink the file with "
        f"{_name_ratchet.UPDATE_ENV}=1 (it cannot grow):\n  " + "\n  ".join(sorted(stale))
    )
