"""Planted violations for ``ring_rung_loss_matches_horizon``."""

from __future__ import annotations

import subprocess
import sys

from spectramr.infrastructure.validation.witness.checks import loss_horizon_checks as lhc
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.infrastructure.validation.witness.subject import WitnessSubject


def _raw(num_rungs: object, *, model_t: int | None = 35, train_t: int | None = 35) -> dict:
    entry = {"name": lhc.LOSS_NAME, "weight": 1.0, "kwargs": {"num_rungs": num_rungs}}
    raw: dict = {"losses": {"kspace_losses": [entry]}, "model": {"model_kwargs": {}}}
    if model_t is not None:
        raw["model"]["model_kwargs"]["timesteps"] = model_t
    if train_t is not None:
        raw["training"] = {"diffusion": {"timesteps": train_t}}
    return raw


def _verdict(raw: dict):
    return lhc.ring_rung_loss_matches_horizon(WitnessSubject.for_ci("arm.yaml", raw))


def test_one_rung_short_of_the_ladder_is_an_error() -> None:
    """Planted: num_rungs 34 against timesteps 35."""
    verdict = _verdict(_raw(34))
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert "num_rungs=34" in verdict.message


def test_a_disagreement_with_either_declaration_is_an_error() -> None:
    """Planted: the strategy's draw bound and the model's embedding are read separately."""
    assert lhc.ring_rung_horizon_defect(_raw(35, model_t=35, train_t=34)) is not None
    assert lhc.ring_rung_horizon_defect(_raw(35, model_t=36, train_t=35)) is not None
    assert lhc.ring_rung_horizon_defect(_raw(35, model_t=None, train_t=34)) is not None


def test_an_arm_with_no_ladder_length_is_an_error() -> None:
    message = lhc.ring_rung_horizon_defect(_raw(35, model_t=None, train_t=None))
    assert message is not None and "no ladder length" in message


def test_a_matching_or_absent_or_disabled_loss_passes() -> None:
    assert _verdict(_raw(35)).passed is True
    assert _verdict({"losses": {"kspace_losses": [{"name": "complex_l1"}]}}).passed is True
    disabled = _raw(3)
    disabled["losses"]["kspace_losses"][0]["enabled"] = False
    assert _verdict(disabled).passed is True


def test_the_witness_is_registered_from_a_cold_import() -> None:
    code = (
        "from spectramr.infrastructure.validation.witness.registry import get_witness_registry;"
        "import spectramr.infrastructure.validation.witness as w;"
        "print('ring_rung_loss_matches_horizon' in {x.name for x in get_witness_registry().all()})"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"
