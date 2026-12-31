"""The shared loader of frozen weights: exact, frozen, hashed, and never on its training people."""

from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from spectramr.infrastructure.checkpointing.frozen import (
    TrainingPeopleOverlapError,
    load_frozen,
    person_id,
    record_path,
    write_training_record,
)
from tests.fixtures.frozen_checkpoint import write_checkpoint

CPU = torch.device("cpu")


@pytest.fixture
def saved(tmp_path):
    torch.manual_seed(0)
    source = nn.Linear(3, 2)
    return source, write_checkpoint(tmp_path / "w.pt", source)


def test_weights_are_loaded_exactly_and_frozen(saved):
    source, path = saved
    target = nn.Linear(3, 2).train()
    frozen = load_frozen(target, path, "generator", CPU, training_people="unknown")
    assert torch.equal(target.weight, source.weight)
    assert not target.training and not any(p.requires_grad for p in target.parameters())
    assert frozen.stamp()["training_people"] == "unknown"
    frozen.refuse_people(["sub-0001"], use="scored")


def test_a_partial_match_raises(saved):
    with pytest.raises(Exception, match=r"weight|shape|missing|size"):
        load_frozen(nn.Linear(4, 2), saved[1], "generator", CPU, training_people="unknown")


def test_the_record_keeps_ids_out_and_refuses_the_training_people(saved):
    _, path = saved
    write_training_record(path, "ulf_paired", ["sub-0011", "0023"], contrast="T1w")
    assert "0011" not in json.loads(record_path(path).read_text())["people"]
    frozen = load_frozen(nn.Linear(3, 2), path, "generator", CPU, training_people="record")
    assert frozen.people == {person_id("ulf_paired", "0011"), person_id("ulf_paired", "0023")}
    assert frozen.about == {"contrast": "T1w"} == frozen.stamp()["about"]
    with pytest.raises(ValueError, match="trained as contrast 'T1w'"):
        load_frozen(
            nn.Linear(3, 2), path, "generator", CPU, training_people="record",
            about={"contrast": "T2w"},
        )  # fmt: skip
    frozen.refuse_people(["0025"], use="scored")
    for name in ("0011", "sub-0011", "sub-0023"):
        with pytest.raises(TrainingPeopleOverlapError, match="scored"):
            frozen.refuse_people(["0025", name], use="scored")


def test_a_missing_or_foreign_record_raises(saved, tmp_path):
    _, path = saved
    with pytest.raises(FileNotFoundError, match="training_people: unknown"):
        load_frozen(nn.Linear(3, 2), path, "generator", CPU, training_people="record")
    other = write_checkpoint(tmp_path / "o.pt", nn.Linear(3, 2))
    record_path(path).write_text(write_training_record(other, "d", ["a"]).read_text())
    with pytest.raises(ValueError, match="belongs to other weights"):
        load_frozen(nn.Linear(3, 2), path, "generator", CPU, training_people="record")


def test_the_declared_sha256_is_checked_and_the_mode_is_closed(saved):
    _, path = saved
    with pytest.raises(ValueError, match="config declares"):
        load_frozen(
            nn.Linear(3, 2), path, "generator", CPU, training_people="unknown", sha256="0" * 64
        )
    with pytest.raises(ValueError, match="training_people must be"):
        load_frozen(nn.Linear(3, 2), path, "generator", CPU, training_people="maybe")
    with pytest.raises(ValueError, match="at least one person"):
        write_training_record(path, "d", [])
