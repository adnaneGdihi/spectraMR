"""SPEC-LIFECYCLE-001 X8: ``declared_compute_budget_fits`` over planted shapes."""

import subprocess
import sys

from spectramr.infrastructure.validation.witness import WitnessSubject
from spectramr.infrastructure.validation.witness.checks import compute_budget_checks as mod


def _cfg(batch: int, patch, masks: int = 1, budget: float | None = 16.0) -> dict:
    return {
        "optimization": {"memory": {"peak_budget_gb": budget}},
        "training": {"strategy_class": "ssdu", "ssdu": {"num_masks": masks}},
        "data": {"loader": {"batch_size": batch}, "sampling": {"patch_size": patch}},
        "model": {"in_channels": 2},
    }


def _run(cfg: dict):
    return mod.declared_compute_budget_fits(WitnessSubject.for_ci(None, cfg))


def test_a_small_step_fits() -> None:
    verdict = _run(_cfg(1, [16, 16, 1]))
    assert verdict.passed and "within" in verdict.message


def test_plant_an_input_alone_over_16_gb_is_refused() -> None:
    verdict = _run(_cfg(64, [2048, 2048, 8]))
    assert not verdict.passed and "peak_budget_gb=16" in verdict.message


def test_plant_k_fold_graphs_push_a_fitting_step_over_the_budget() -> None:
    assert _run(_cfg(8, [512, 512, 1], masks=1)).passed
    assert not _run(_cfg(8, [512, 512, 1], masks=1000)).passed


def test_auto_patch_is_reported_as_not_evaluated_not_as_fitting() -> None:
    verdict = _run(_cfg(1, "auto"))
    assert verdict.passed and "not evaluated" in verdict.message


def test_no_configured_budget_refuses_nothing() -> None:
    verdict = _run(_cfg(64, [2048, 2048, 8], budget=None))
    assert verdict.passed and "unset" in verdict.message


def test_the_witness_is_reachable_from_a_cold_import_and_refuses_through_the_gate() -> None:
    code = (
        "import spectramr.infrastructure.validation.witness as w;"
        "from spectramr.infrastructure.validation.witness import Tier, WitnessSubject, run_witnesses;"
        "cfg={'optimization': {'memory': {'peak_budget_gb': 16.0}},"
        "'training': {'strategy_class': 'ssdu', 'ssdu': {'num_masks': 1}},"
        "'data': {'loader': {'batch_size': 64}, 'sampling': {'patch_size': [2048, 2048, 8]}},"
        "'model': {'in_channels': 2}};"
        "s=WitnessSubject.for_ci(None, cfg);"
        "v=[x for x in run_witnesses(s, tiers=frozenset({Tier.T0})) if x.witness_name=='declared_compute_budget_fits'];"
        "print([x.passed for x in v])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "[False]"
