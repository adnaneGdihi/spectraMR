"""One CPU ``train_step`` of every registered training strategy against a committed record.

A record holds the step's losses (and their key order), its metrics, and per optimizer and
network the size and direction of the parameter update. Listed strategies cannot be driven
on synthetic data; each must still fail with its recorded error type.

Not covered: validation, warm-up (the step runs at iteration 5000), a second step, scheduler
and EMA updates, AMP, gradient clipping (off, so an update carries the gradient), dp/ddp, the
real networks (stand-ins, except tiny instances of a few; see ``REAL``),
and the lpips/perceptual losses, which download weights.

Regenerate, only with an intended behaviour change that the commit names::

    SPECTRAMR_REGEN_GOLDEN=1 pytest <this file> -rs

Only records that no longer match are rewritten; each one is reported as a skip.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.fixtures.golden_compare import check_golden, golden_mismatch, to_jsonable
from tests.fixtures.golden_io import GOLDEN_ROOT, load_json, pin_environment, regenerating

from ._strategy_recordings import (
    LR,
    RECORD_DIR,
    load_manifest,
    step_record,
    strategy_classes,
)

_MANIFEST = load_manifest()
RECORDED: dict[str, Any] = _MANIFEST["recorded"]
UNBUILDABLE: dict[str, Any] = _MANIFEST["unbuildable"]
#: Pinned: a strategy leaves this set by gaining a record, and none may join it.
UNBUILDABLE_NAMES = frozenset(
    [
        "B0MappingStrategy",
        "ClassicalKSpaceReconStrategy",
        "ContrastivePretrainingStrategy",
        "CorruptionCalibrationStrategy",
        "CrossScannerMRFHarmonisationStrategy",
        "DINOPretrainingStrategy",
        "DataEfficiencyHarnessStrategy",
        "DisentangledDiffusionStrategy",
        "HardwareWarpCalibrationStrategy",
        "IBVFTrainingStrategy",
        "NonCartesianReconStrategy",
        "PaDNetTrainingStrategy",
        "PairedSynthesisStrategy",
        "RiemannianBlochDiffusionStrategy",
        "RiemannianDFCDiffusionStrategy",
        "SegmentationStrategy",
        "SpatiotemporalMRFReconStrategy",
        "SpinSDEStrategy",
        "TRELLISTrainingStrategy",
        "TeichmullerColdDiffusionStrategy",
        "TrajectoryReconstructionStrategy",
        "TttAdaptationStrategy",
        "TwinLikelihoodDPSStrategy",
    ]
)
#: The record the planted violations perturb.
PLANT = "ReconstructionTrainingStrategy"
#: A manifest entry with an ``isa`` compares its values on that instruction set only.
_ISA = torch.backends.cpu.get_cpu_capability()


def _record(name: str, tmp_path: Path, arm: Path | None = None) -> dict[str, Any]:
    entry = {**UNBUILDABLE, **RECORDED}[name]
    return step_record(
        arm or RECORD_DIR / "arms" / f"{name}.yaml",
        entry["batch"],
        tmp_path,
        stub=entry.get("stub", ""),
        extra=tuple(entry.get("extra", ())),
        lr=float(entry.get("lr", LR)),
    )


def _other_isa(name: str) -> bool:
    """A stand-in so ill-conditioned that rounding on another instruction set moves its values."""
    return RECORDED[name].get("isa", _ISA) != _ISA


def _structure(record: Any) -> Any:
    """The record with its floats blanked: keys, shapes and dtypes are left."""
    if isinstance(record, dict):
        return {k: _structure(v) for k, v in record.items()}
    if isinstance(record, list):
        return [_structure(v) for v in record]
    return "float" if isinstance(record, float) else record


def _regenerate(relpath: str, record: dict[str, Any]) -> None:
    path = GOLDEN_ROOT / relpath
    old = load_json(path) if path.is_file() else None
    if old is not None and not golden_mismatch(relpath, record):
        return
    check_golden(relpath, record)
    new = load_json(path)
    changed = sorted(k for k in set(old or {}) | set(new) if (old or {}).get(k) != new.get(k))
    pytest.skip(f"regenerated {relpath}: {'new' if old is None else 'changed'} {changed}")


def test_every_registered_strategy_is_recorded_or_listed() -> None:
    names = set(strategy_classes())
    assert names == set(RECORDED) | set(UNBUILDABLE)
    assert not set(RECORDED) & set(UNBUILDABLE)


def test_the_unbuildable_set_is_pinned() -> None:
    assert set(UNBUILDABLE) == UNBUILDABLE_NAMES


def test_no_arm_or_record_is_orphaned() -> None:
    arms = {p.stem for p in (RECORD_DIR / "arms").glob("*.yaml")}
    assert arms == set(RECORDED) | set(UNBUILDABLE)
    assert {p.stem for p in RECORD_DIR.glob("*.json")} == set(RECORDED)


@pytest.mark.parametrize("name", sorted(UNBUILDABLE))
def test_listed_strategy_still_fails_as_recorded(name: str, tmp_path: Path, monkeypatch) -> None:
    pin_environment(monkeypatch, tmp_path)
    try:
        _record(name, tmp_path)
    except Exception as err:
        assert type(err).__name__ == UNBUILDABLE[name]["error"], str(err)
    else:
        pytest.fail(f"{name} now runs: move it to the recorded entries")


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_train_step_matches_the_recording(name: str, tmp_path: Path, monkeypatch) -> None:
    pin_environment(monkeypatch, tmp_path)
    relpath = f"strategies/recordings/{name}.json"
    if _other_isa(name):
        stored = load_json(GOLDEN_ROOT / relpath)
        assert _structure(to_jsonable(_record(name, tmp_path))) == _structure(stored)
    elif regenerating():
        _regenerate(relpath, _record(name, tmp_path))
    else:
        check_golden(relpath, _record(name, tmp_path))


def test_the_record_repeats_within_one_process(tmp_path: Path, monkeypatch) -> None:
    pin_environment(monkeypatch, tmp_path)
    assert to_jsonable(_record(PLANT, tmp_path)) == to_jsonable(_record(PLANT, tmp_path))


def test_the_record_goes_red_on_a_changed_loss_weight(tmp_path: Path, monkeypatch) -> None:
    pin_environment(monkeypatch, tmp_path)
    arm = yaml.safe_load((RECORD_DIR / "arms" / f"{PLANT}.yaml").read_text())
    arm["losses"]["image_losses"][0]["weight"] *= 2.0
    planted = tmp_path / "planted.yaml"
    planted.write_text(yaml.safe_dump(arm))
    assert golden_mismatch(f"strategies/recordings/{PLANT}.json", _record(PLANT, tmp_path, planted))


def test_the_record_goes_red_on_a_skipped_optimizer_step(tmp_path: Path, monkeypatch) -> None:
    pin_environment(monkeypatch, tmp_path)
    for cls in (torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW):
        monkeypatch.setattr(cls, "step", lambda self, closure=None: None)
    with pytest.raises(AssertionError, match="moved no parameter"):
        _record(PLANT, tmp_path)


def test_a_step_near_the_absolute_tolerance_still_compares_by_ratio() -> None:
    """2 % of a 1e-5 update is below the absolute tolerance the losses use."""
    relpath = "strategies/recordings/ConformalMRFDictlessReconStrategy.json"
    record = load_json(GOLDEN_ROOT / relpath)
    owner = next(m for m in record["updates"].values() if "max_update" in m)
    assert 0 < owner["max_update"] < 5e-5
    owner["max_update"] *= 1.02
    assert golden_mismatch(relpath, record)
