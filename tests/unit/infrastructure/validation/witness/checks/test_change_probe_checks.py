"""Planted violations for ``change_probe_is_supplied``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.change_probe import ChangeProbeConfigSchema
from spectramr.infrastructure.training.utils import kspace_view
from spectramr.infrastructure.validation.witness import get_witness_registry
from spectramr.infrastructure.validation.witness.checks import change_probe_checks as cpc
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

PLAIN, PAIR = ChangeProbeConfigSchema(), ChangeProbeConfigSchema(pair_difference={})


def _verdict(
    monkeypatch, names, probe=PLAIN, *, log=False, input_type="kspace", strategy=None, **data
):
    monkeypatch.setattr(cpc, "_resolve_strategy", lambda _s: strategy)
    monkeypatch.setattr(kspace_view, "log_scaling_enabled", lambda _c: log)
    fields = {
        "emit_alternate_input": True,
        "emit_heldout_repetitions": True,
        "coil_maps_root": "maps",
        **data,
    }
    settings = SimpleNamespace(
        validation=SimpleNamespace(scoring=SimpleNamespace(compute=names, change_probe=probe)),
        data=SimpleNamespace(**fields),
        model=SimpleNamespace(input_type=input_type),
    )
    return cpc.change_probe_is_supplied(WitnessSubject.for_audit(None, settings))


@pytest.mark.parametrize(
    ("names", "kwargs", "reason"),
    [
        (["change_mdc"], {"probe": None}, "is not set"),
        (["psnr"], {}, "no change metric"),
        (["change_mdc"], {"input_type": "image"}, "input_type"),
        (["change_mdc"], {"emit_alternate_input": False}, "emit_alternate_input"),
        (["change_mdc"], {"emit_heldout_repetitions": False}, "emit_heldout_repetitions"),
        (["change_mdc"], {"log": True}, "log-compresses"),
        (["pair_error"], {}, "pair_difference is not set"),
        (["pair_error"], {"probe": PAIR, "coil_maps_root": None}, "coil_maps_root"),
        (["change_mdc"], {"probe": PAIR}, "no pair metric"),
    ],
)
def test_each_violation_is_an_error(monkeypatch, names, kwargs, reason) -> None:
    verdict = _verdict(monkeypatch, names, **kwargs)
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert reason in verdict.message


@pytest.mark.parametrize(
    ("names", "probe"), [(["psnr"], None), (["change_mdc"], PLAIN), (["pair_error"], PAIR)]
)
def test_a_consistent_arm_passes(monkeypatch, names, probe) -> None:
    assert _verdict(monkeypatch, names, probe).passed is True


def test_a_strategy_that_reads_the_measurement_from_the_batch_passes(monkeypatch) -> None:
    reader = SimpleNamespace(validation_reads_context_measurement=True)
    assert _verdict(monkeypatch, ["change_mdc"], input_type="image", strategy=reader).passed


def test_the_check_is_registered() -> None:
    assert "change_probe_is_supplied" in {w.name for w in get_witness_registry().all()}
