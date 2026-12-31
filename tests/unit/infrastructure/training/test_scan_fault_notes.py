"""The faults of the scans an agent took are those the simulator played. SIMULATED data."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.scan_faults import FAULT_NAMES
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.scan_environment import ScanEnvironment
from spectramr.infrastructure.training.scan_fault_notes import (
    NOTE_WIDTH,
    error_faults,
    read_columns,
)

from ._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")

PATIENT = ("train", "brain/healthy", 0)
MOTION = FAULT_NAMES.index("motion")


def _env(errors: dict | None, **over) -> ScanEnvironment:
    data = twin_data().model_dump(exclude_unset=True)
    if errors:
        data["scanners"]["nominal"]["errors"] = errors
    agent = agent_block(**{"state": "settings", "faults": {"read": ["motion", "noise"]}, **over})
    env = ScanEnvironment(type(twin_data())(**data), agent, SeedPlan(master=1), torch.device("cpu"))
    env.note_faults()
    return env


def test_a_movement_is_noted_and_the_note_of_an_average_is_the_largest() -> None:
    env = _env({"motion": {"kind": "drift", "translation_mm": 4.0, "rotation_deg": 2.0}})
    episode = env.reset([PATIENT], ["nominal"])
    one = episode.notes[0, 0].clone()
    assert one[MOTION] > 0 and one[2 * len(FAULT_NAMES) :].any()
    env.step(episode, [0])
    assert (episode.notes[0, 0] >= one).all() and not torch.equal(episode.notes[0, 0], one)
    assert torch.equal(
        error_faults(episode.notes)[0], episode.notes[0, :, : len(FAULT_NAMES)].amax(0)
    )


def test_a_scan_without_movement_notes_none() -> None:
    env = _env(None)
    episode = env.reset([PATIENT], ["nominal"])
    assert episode.notes[0, 0, MOTION] == 0
    assert episode.notes[0, 0, FAULT_NAMES.index("noise")] > 0


def test_a_lost_note_is_simulated_again() -> None:
    env = _env({"motion": {"kind": "drift", "translation_mm": 4.0}})
    first = env.reset([PATIENT], ["nominal"]).notes.clone()
    env.fault_notes._notes.clear()
    assert torch.equal(env.reset([PATIENT], ["nominal"]).notes, first)


def test_the_columns_of_a_name() -> None:
    f = len(FAULT_NAMES)
    assert read_columns(["noise"]) == [FAULT_NAMES.index("noise"), f + FAULT_NAMES.index("noise")]
    assert read_columns(["motion"])[2:] == list(range(2 * f, NOTE_WIDTH))
    with pytest.raises(RuntimeError, match="not kept"):
        error_faults(torch.zeros(1, 2, 0))
