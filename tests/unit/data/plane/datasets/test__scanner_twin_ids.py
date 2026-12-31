"""A batch's subject ids name the patient the datasets simulated."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.data.plane.datasets._scanner_twin_ids import (
    first_volunteers,
    patient_of,
    subject_in,
    subject_of,
)


def test_a_subject_id_reads_back() -> None:
    assert patient_of("sim-heldout-brain.stroke.acute-7") == ("heldout", "brain/stroke/acute", 7)


def test_anything_else_is_refused() -> None:
    with pytest.raises(ValueError):
        patient_of("sub001")


def test_a_subject_id_is_read_back_from_itself_and_from_a_case_id():
    subject = subject_of("heldout", "brain/stroke/acute", 3)
    assert patient_of(subject) == ("heldout", "brain/stroke/acute", 3)
    assert subject_in(f"x/{subject}-t1w/0", "heldout") == subject
    assert subject_in(subject, "probe") is None


def test_the_first_person_of_each_class_read_from_files_is_found():
    people = {"brain/measured": "A", "brain/healthy": None}
    dataset = SimpleNamespace(
        scanner=SimpleNamespace(classes=list(people)),
        volunteer=lambda name, index: people[name], patient_seed=lambda name, index: 7 + index,
    )  # fmt: skip
    assert first_volunteers(dataset) == {"brain/measured": (7, "A")}
