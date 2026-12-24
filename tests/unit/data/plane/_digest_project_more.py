"""The ``project+`` digest section: the project stages whose only pin was a parity test against the
Python owner. Each case's inputs (and given draws) live in a ``_golden_*`` module, which
``test_golden_inputs_owner.py`` runs through the owner; ``_digest_project`` stays untouched."""

from __future__ import annotations

import importlib

MODULES = ("_golden_det", "_golden_draws", "_golden_draws2", "_golden_physics", "_golden_libm")


def project_more() -> dict[str, str]:
    from tests.unit.data.plane._digest import digest

    out = {}
    for name in MODULES:
        cases = importlib.import_module(f"tests.unit.data.plane.{name}").CASES
        for case, run in cases.items():
            out[f"project+[{case}]"] = digest(run())
    return out
