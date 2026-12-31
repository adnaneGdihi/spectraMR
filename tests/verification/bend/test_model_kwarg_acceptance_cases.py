"""The Python half of construct/model_kwarg_acceptance, checked without the Bend binary.

The named routes fare as the proposed law says on the live judge and snapshot lift, they
cover every outcome, each planted Python mutant changes a named verdict, every loadable
inprogress arm outside the scope is accepted, and the scoped-out set is exactly the classes
that still carry a readership, fold or refusal hook. The Bend comparison is
test_bend_model_kwarg_acceptance.py.
"""

from __future__ import annotations

import model_kwarg_acceptance_cases as cases
import model_kwarg_acceptance_harness as h
import model_kwarg_acceptance_mutants as mutants
import pytest
from bend_toolchain import REPO
from model_kwarg_acceptance_harness import EVERY_ROUTE
from model_kwarg_acceptance_mutants import apply_python_mutant

pytestmark = pytest.mark.formal

#: The hooks that decide what a key becomes, and the one that only refuses.
_DECIDING = ("model_kwarg_readership", "fold_legacy_model_kwargs")
_REFUSING = "model_kwarg_refusals"


def _verdicts(rows: list[h.Case]) -> dict[tuple[str, str, str], int]:
    return {(c.where, c.key, c.call): c.python for c in rows}


@pytest.fixture(scope="module")
def named() -> list[h.Case]:
    return cases.named_cases()


@pytest.mark.parametrize("name", sorted(cases.NAMED))
def test_the_named_route_fares_as_the_law_says(name: str, named: list[h.Case]) -> None:
    *_, key, authored, snapshot = cases.NAMED[name]
    got = {
        c.call.split("{", 2)[1].split("{")[0]: c.python
        for c in named
        if (c.where, c.key) == (name, key)
    }
    assert got == {"M.Authored": h.CODE[authored], "M.Snapshot": h.CODE[snapshot]}, got


def test_the_named_cases_reach_every_outcome(named: list[h.Case]) -> None:
    missing = EVERY_ROUTE - {c.python for c in named}
    assert not missing, [h.OUT[m] for m in sorted(missing)]


@pytest.mark.parametrize("name", sorted(mutants.PYTHON))
def test_planted_python_mutant_changes_a_named_verdict(
    name: str, named: list[h.Case], monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _verdicts(named)
    apply_python_mutant(monkeypatch, name)
    try:
        after = _verdicts(cases.named_cases())
    except Exception:  # a mutant that crashes the judge is caught as well
        return
    assert after != before, name


def test_the_scoped_out_types_are_the_hooked_classes() -> None:
    """When kwargs step 4c-3 removes the hooks, this fails: drop SCOPED_OUT with them."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    types = {t: e["class"] for t, e in MODEL_REGISTRY.items()}
    deciding = {t for t, c in types.items() if any(hasattr(c, a) for a in _DECIDING)}
    assert deciding <= cases.SCOPED_OUT
    refusing = {t for t, c in types.items() if hasattr(c, _REFUSING)}
    assert refusing == cases.SCOPED_OUT | cases.REFUSAL_HOOK_ONLY


def test_every_loadable_inprogress_arm_is_accepted() -> None:
    live = cases.live_cases()
    assert len({c.where for c in live}) >= 300, len(live)
    accepted = {h.CODE["M.Accepted{}"], h.CODE["M.Unverified{}"]}
    types = {t for c in live for t in cases.model_types((REPO / c.where).read_text())}
    assert types >= cases.REFUSAL_HOOK_ONLY
    refused = [(c.where, c.key, c.python) for c in live if c.python not in accepted]
    assert not refused, refused[:10]
