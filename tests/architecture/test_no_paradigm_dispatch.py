"""Fitness function: behaviour never branches on a paradigm label.

A strategy's ``paradigm`` (and the retiring ``training.training_mode``) labels runs
for reports and grouping; behaviour comes from the strategy class and its declared
capabilities. The scanner (``_paradigm_dispatch.py``) lists every comparison,
membership test, ``match`` and table lookup on a paradigm value under ``src/``.

The baseline ``baselines/paradigm_dispatch.txt`` records the debt that existed when
the rule was adopted. Unlike the older ratchets it is hard on all four edges, because
it was born from a fresh measurement and so carries no #629 flag day:

* a scope not in the baseline fails;
* a listed scope whose branch count grew fails;
* a listed scope that no longer branches fails until its entry is removed;
* a file the scanner cannot parse fails.

``SPECTRAMR_UPDATE_ARCH_BASELINE=1`` may only drop entries and lower counts here.
Planted violations: ``tests/unit/architecture/test_paradigm_dispatch_plants.py``.
"""

from __future__ import annotations

import pytest

from ._fitness_lib import (
    REPO_ROOT,
    SRC_ROOT,
    baseline_identity,
    clamp_to_recorded,
    grown_measurements,
    load_baseline,
    should_update_baseline,
    stale_identities,
    write_baseline,
)
from ._paradigm_dispatch import scan_paradigm_branches

pytestmark = pytest.mark.architecture

BASELINE = "paradigm_dispatch.txt"
HEADER = "Behavioural branches on a paradigm / training_mode value (shrink only)"


def ratchet_findings(baselined: set[str], current: set[str]) -> dict[str, list[str]]:
    """New, grown and stale entries against a shrink-only baseline. Pure, so it is planted."""
    listed = {baseline_identity(e) for e in baselined}
    return {
        "new": sorted(e for e in current if baseline_identity(e) not in listed),
        "grown": sorted(
            f"{k}: {old} -> {now}"
            for k, (old, now) in grown_measurements(baselined, current).items()
        ),
        "stale": sorted(stale_identities(baselined, current)),
    }


def shrink_only(baselined: set[str], current: set[str]) -> set[str]:
    """What update mode may write: listed scopes only, never a higher count."""
    listed = {baseline_identity(e) for e in baselined}
    return clamp_to_recorded(baselined, {e for e in current if baseline_identity(e) in listed})


def test_no_new_paradigm_dispatch() -> None:
    current, errors, _labels = scan_paradigm_branches(SRC_ROOT, REPO_ROOT)
    assert not errors, "the paradigm-dispatch scanner could not parse:\n  " + "\n  ".join(errors)
    baselined = load_baseline(BASELINE)
    if should_update_baseline():
        write_baseline(BASELINE, shrink_only(baselined, current), header=HEADER)
        return
    found = ratchet_findings(baselined, current)
    assert not found["new"], (
        "New behavioural branch on a paradigm/training_mode value. Ask the strategy "
        "class for the capability instead (StrategyCapabilities):\n  " + "\n  ".join(found["new"])
    )
    assert not found["grown"], "A baselined scope gained paradigm branches:\n  " + "\n  ".join(
        found["grown"]
    )
    assert not found["stale"], (
        f"Fixed scopes are still listed; remove them from baselines/{BASELINE}:\n  "
        + "\n  ".join(found["stale"])
    )
