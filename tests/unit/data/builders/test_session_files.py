"""``data.mixed.session_files``: a folder of session files beside simulated sessions."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from pydantic import ValidationError

from spectramr.core.seeding import SeedPlan, install_plan
from spectramr.data.builders.session_files import session_inference_loader
from spectramr.data.session_file import write_session_file
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from spectramr.infrastructure.builders.directors.mixed import build_mixed_dataloaders
from tests.unit.data._session_files import NAMES, record, scan, tiny_arm

SETS = {"required": ["t1w"], "count": [2, 4]}


def _mixed(folder, **more) -> dict[str, Any]:
    return {"real_share": 0.5, "session_files": {"folder": str(folder)}, **more}


def _build(config):
    install_plan(SeedPlan.from_settings(config))
    director = DataPipelineDirector(config, torch.device("cpu"))
    train, _ = build_mixed_dataloaders(director, num_workers=0, persistent_workers=False)
    return director, train


def test_the_real_side_of_an_epoch_is_the_files(tmp_path) -> None:
    write_session_file(tmp_path / "a.h5", record(("t1w",), subject="incoming-a"))
    write_session_file(tmp_path / "b.h5", record(NAMES, subject="incoming-b"))
    director, train = _build(
        tiny_arm(mixed=_mixed(tmp_path), contrast_sets=SETS, phase_encode_axis=-1)
    )
    assert train.stamp()["batches_per_epoch"] == {"simulated": 2, "real": 2}
    real = list(train.real)
    assert len(real) == 2 and all(b["free_contrast_gain"].all() for b in real)
    subjects = {s for b in real for s in b["subject_id"]}
    assert subjects <= {"incoming-a", "incoming-b"}
    for batch in real:
        assert batch["contrast_kspace"].shape[:3] == (2, 4, 2)
        counts = {"incoming-a": 1, "incoming-b": 4}
        assert batch["contrast_present"].sum(1).tolist() == [counts[s] for s in batch["subject_id"]]
        assert not batch["has_reference_contrasts"].any()
    stamp = director.split_provenance.mixed["real"]
    assert stamp == {
        "folder": str(tmp_path), "line_axes": [-1], "people": 2, "files": 2, "slices": 4,
    }  # fmt: skip


def test_a_file_that_cannot_be_trained_on_is_refused(tmp_path) -> None:
    write_session_file(tmp_path / "part" / "a.h5", record(("t1w",)))
    with pytest.raises(ValueError, match="cannot be told that a contrast is missing"):
        _build(tiny_arm(mixed=_mixed(tmp_path / "part"), phase_encode_axis=-1))
    rows = record(contrasts={n: scan(axis=-2) for n in NAMES})
    write_session_file(tmp_path / "rows" / "a.h5", rows)
    with pytest.raises(ValueError, match="allow_different_line_axes"):
        _build(tiny_arm(mixed=_mixed(tmp_path / "rows"), phase_encode_axis=-1))
    allowed = _mixed(tmp_path / "rows", allow_different_line_axes=True)
    _build(tiny_arm(mixed=allowed, phase_encode_axis=-1))


def test_declarations_that_do_not_fit_are_refused(tmp_path) -> None:
    for mixed, reason in (
        (_mixed(tmp_path, validate_real=True), "validate_real is not read"),
        (_mixed(tmp_path, real={}), "exactly one of real"),
        ({"real_share": 0.5}, "exactly one of real"),
    ):
        with pytest.raises(ValidationError, match=reason):
            tiny_arm(mixed=mixed)
    block = {"folder": "x", "contrasts": [{"contrast": "SWI", "protocol": "swi"}]}
    with pytest.raises(ValidationError, match="correspond to protocols"):
        tiny_arm(mixed={"real_share": 0.5, "session_files": block})


def test_the_inference_loader_serves_every_slice_in_order(tmp_path) -> None:
    path = write_session_file(tmp_path / "a.h5", record())
    loader = session_inference_loader(tiny_arm().data, [path], allow_missing=False)
    assert [b["file_id"] for b in loader] == [["a-slice00"], ["a-slice01"]]


def test_files_that_cannot_share_a_batch_are_named(tmp_path) -> None:
    write_session_file(tmp_path / "a.h5", record(subject="a"))
    write_session_file(tmp_path / "b.h5", record(subject="b", origin="simulated"))
    with pytest.raises(
        ValueError, match=r"a\.h5 has \(2, 32, 32, 'measured'\).*b\.h5: .*simulated"
    ):
        _build(tiny_arm(mixed=_mixed(tmp_path), phase_encode_axis=-1))


def test_files_that_hold_different_things_are_named_before_training(tmp_path) -> None:
    write_session_file(tmp_path / "a.h5", record())
    write_session_file(
        tmp_path / "b.h5", record(contrasts={n: scan(averages=2.0) for n in NAMES}, subject="p2")
    )
    with pytest.raises(ValueError, match=r"averages of .*a.h5 and b.h5"):
        _build(tiny_arm(mixed=_mixed(tmp_path), phase_encode_axis=-1))
    row = {"contrast": "T1", "protocol": "t1w", "slice_mm": 5.0}
    with pytest.raises(ValidationError, match="slice_mm is not read"):
        tiny_arm(mixed={"real_share": 0.5, "session_files": {"folder": "x", "contrasts": [row]}})
