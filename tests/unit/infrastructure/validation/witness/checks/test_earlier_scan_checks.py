"""Planted violations for ``earlier_scan_is_supplied`` and for the arm's data at load."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from spectramr.config.schemas.training.earlier_scan import EarlierScanConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.strategies.earlier_scan import EarlierScanMixin
from spectramr.infrastructure.validation.witness.checks import earlier_scan_checks as esc
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

READER, PLAIN = "earlier_scan_unrolled", "unrolled_reconstruction"
ARM = Path("experiments/inprogress/change_sensitivity/earlier_given_m4raw_r4.yaml")


def _load(tmp_path: Path, *, scans: int = 1, visit: str | None = None, **data) -> TrainingSettings:
    arm = yaml.safe_load(ARM.read_text())
    arm["data"].update(data)
    arm["training"]["ssdu"]["earlier_scan"]["scans"] = scans
    probe = None if visit is None else {"earlier_visit": visit}
    arm["validation"]["scoring"].update(compute=["psnr"], change_probe=probe)
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(arm))
    return TrainingSettings.from_yaml(path)


def _verdict(monkeypatch, model: str, options, strategy: type):
    monkeypatch.setattr(esc, "_resolve_strategy", lambda _s: strategy)
    settings = SimpleNamespace(
        model=SimpleNamespace(model_type=model),
        training=SimpleNamespace(ssdu=SimpleNamespace(earlier_scan=options)),
    )
    return esc.earlier_scan_is_supplied(WitnessSubject.for_audit(None, settings))


@pytest.mark.parametrize(
    ("model", "options", "strategy"),
    [
        (READER, None, EarlierScanMixin),
        (READER, EarlierScanConfigSchema(), object),
        (PLAIN, EarlierScanConfigSchema(), EarlierScanMixin),
    ],
)
def test_each_violation_is_an_error(monkeypatch, model, options, strategy) -> None:
    verdict = _verdict(monkeypatch, model, options, strategy)
    assert verdict.passed is False and verdict.severity is Severity.ERROR


@pytest.mark.parametrize(("model", "options"), [(READER, EarlierScanConfigSchema()), (PLAIN, None)])
def test_a_matching_arm_passes(monkeypatch, model, options) -> None:
    assert _verdict(monkeypatch, model, options, EarlierScanMixin).passed is True


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("target_mode", "phase_aligned_mean", "rep_pair"),
        ("emit_heldout_repetitions", False, "earlier_scan"),
    ],
)
def test_the_arm_does_not_load_without_its_repetitions(tmp_path, key, value, message) -> None:
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, **{key: value})


def test_the_arm_loads_without_change_metrics(tmp_path) -> None:
    training = _load(tmp_path).training
    assert training and training.ssdu and training.ssdu.earlier_scan


TWO = {"target_mode": "phase_aligned_mean", "nex_target_exclude_input": True}


def test_two_earlier_scans_load_with_the_mean_of_the_others(tmp_path) -> None:
    training = _load(tmp_path, scans=2, visit="full_mean", **TWO).training
    assert training and training.ssdu and training.ssdu.earlier_scan
    assert training.ssdu.earlier_scan.scans == 2


@pytest.mark.parametrize(
    ("scans", "visit", "data", "message"),
    [
        (2, None, {}, "phase_aligned_mean"),
        (2, None, TWO | {"nex_target_exclude_input": False}, "nex_target_exclude_input"),
        (2, "full", TWO, "full_mean"),
        (1, "full_mean", {}, "full_mean"),
    ],
)
def test_the_number_of_scans_must_match_data_and_scoring(
    tmp_path, scans, visit, data, message
) -> None:
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, scans=scans, visit=visit, **data)
