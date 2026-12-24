"""Per-record B0 stamps on the unpaired NIfTI dataset and the stamp helper."""

from __future__ import annotations

import pytest
import torch

from spectramr.data import plane as tio
from spectramr.data.index.field_strength_pair import stamp_field_strength_pair


def _rec(**extra) -> dict:
    rec = {
        "subject_id": "sub-0001",
        "primary_path": "/a/ulf1.nii.gz",
        "target_path": "/b/hf1.nii.gz",
        "file_id": "sub-0001_T1w",
        "input_field": 0.064,
        "target_field": 3.0,
    }
    rec.update(extra)
    return rec


def _blank() -> tio.Subject:
    return tio.Subject(image=tio.ScalarImage(tensor=torch.zeros(1, 2, 2, 2)))


def test_stamp_helper_writes_both_domains() -> None:
    subject = _blank()
    stamp_field_strength_pair(subject, _rec(), _rec())
    assert subject["field_strength_source_t"].item() == pytest.approx(0.064)
    assert subject["field_strength_t"].item() == pytest.approx(3.0)


def test_stamp_helper_swap_exchanges_domains() -> None:
    subject = _blank()
    stamp_field_strength_pair(subject, _rec(), _rec(), swap=True)
    assert subject["field_strength_source_t"].item() == pytest.approx(3.0)
    assert subject["field_strength_t"].item() == pytest.approx(0.064)


def test_stamp_helper_raises_when_target_field_absent() -> None:
    rec = _rec()
    del rec["target_field"]
    with pytest.raises(ValueError, match="target_field"):
        stamp_field_strength_pair(_blank(), _rec(), rec)


def test_manifest_metadata_labels_stamp_tesla() -> None:
    """The ulf_paired manifest states fields as ``metadata`` labels; they stamp as Tesla."""
    rec = _rec(metadata={"field_strength_input": "64mT", "field_strength_target": "3T"})
    del rec["input_field"], rec["target_field"]
    subject = _blank()
    stamp_field_strength_pair(subject, rec, rec)
    assert subject["field_strength_source_t"].item() == pytest.approx(0.064)
    assert subject["field_strength_t"].item() == pytest.approx(3.0)


@pytest.mark.parametrize("label", ["64 mT", "3.0T", "0.3T"])
def test_field_label_parses(label: str) -> None:
    from spectramr.data.index.field_strength_pair import field_label_to_tesla

    assert field_label_to_tesla(label) == pytest.approx({"64 mT": 0.064, "3.0T": 3.0, "0.3T": 0.3}[label])


@pytest.mark.parametrize("label", ["ULF", "64", "3 Tesla"])
def test_unparseable_field_label_raises(label: str) -> None:
    rec = _rec(metadata={"field_strength_input": label, "field_strength_target": "3T"})
    del rec["input_field"]
    with pytest.raises(ValueError, match="field label"):
        stamp_field_strength_pair(_blank(), rec, rec)
