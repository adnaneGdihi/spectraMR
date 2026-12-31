from types import SimpleNamespace

import pytest
import torch
import yaml

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.real_sessions import (
    real_session_loader,
    session_test_loader,
    session_validation_loader,
)
from spectramr.data.index import real_sessions as index
from spectramr.data.plane.loader import SubjectsLoader
from spectramr.data.plane.mixed_loader import MixedLoader
from spectramr.data.splits.split_guard import SplitLeakError
from tests.unit.data._real_sessions import sessions_config, write_people


def _data(sessions):
    """The data block, with the parts of ``data.mixed`` the builders read."""
    base = DataConfigSchema()
    return base.model_copy(
        update={
            "mixed": SimpleNamespace(real_sessions=sessions),
            "loader": base.loader.model_copy(update={"batch_size": 2}),
            "processing": base.processing.model_copy(update={"enable_kspace_normalization": False}),
        }
    )


def _session(tmp_path, subject):
    doc = {
        "session_version": "1",
        "subject_id": subject,
        "contrasts": {n: {"files": [f"0_{n}01.h5", f"0_{n}02.h5"]} for n in ("T1", "FLAIR")},
    }
    path = tmp_path / f"{subject}.yaml"
    path.write_text(yaml.safe_dump(doc))
    return str(path)


def test_test_loader_serves_session_files_and_refuses_a_trained_person(tmp_path):
    config = sessions_config(write_people(tmp_path))
    write_people(tmp_path / "other")  # files of their own: a training file is refused
    new = config.model_copy(update={"test_sessions": [_session(tmp_path / "other", "new")]})
    batches = list(session_test_loader(_data(new), 1))
    assert len(batches) == 2 and batches[0]["observed_contrasts"].shape == (1, 2, 32, 32)
    seen = new.model_copy(update={"test_sessions": [_session(tmp_path, "1")]})
    with pytest.raises(SplitLeakError):
        session_test_loader(_data(seen), 1)


def test_mixed_epoch_holds_one_side_a_batch_and_leaves_images_real(tmp_path):
    data = _data(sessions_config(write_people(tmp_path)))
    keys = ("input", "target")
    simulated = SubjectsLoader(
        [{k: torch.zeros(2, 32, 32) for k in keys} for _ in range(4)],
        collate_fn=torch.utils.data.default_collate,
        batch_size=2,
        shuffle=True,
    )
    simulated.draw_role = "train"
    real, stamp = real_session_loader(data, simulated, SeedPlan(master=3))
    assert stamp["people"] == 2 and stamp["slices"] == 4
    loader = MixedLoader(simulated, real, 0.5, SeedPlan(master=0), coils=False)
    sides = []
    for batch in loader:
        sides.append(batch["data_side"])
        assert batch["input"].shape == (2, 2, 32, 32) and not batch["input"].is_complex()
    assert sorted(sides) == ["real", "real", "simulated", "simulated"]


def test_validation_loader_serves_the_validation_manifest_in_order(tmp_path):
    manifest = write_people(tmp_path)
    config = sessions_config(manifest).model_copy(update={"validation_manifest": str(manifest)})
    loader = session_validation_loader(_data(config), 2)
    subjects = [s for batch in loader for s in batch["subject_id"]]
    assert subjects == ["0", "0", "1", "1"]


def test_training_files_are_refused_under_another_subject_name(tmp_path):
    config = sessions_config(write_people(tmp_path))
    other = tmp_path / "other.yaml"
    contrasts = {c: {"files": [f"0_{c}{r:02d}.h5" for r in (1, 2)]} for c in ("T1", "FLAIR")}
    other.write_text(
        yaml.safe_dump({"session_version": "1", "subject_id": "patientX", "contrasts": contrasts})
    )
    listed = config.model_copy(update={"test_sessions": [str(other)]})
    with pytest.raises(Exception, match=r"patientX|leak|share|overlap"):
        session_test_loader(_data(listed), 1)


def test_a_person_of_the_validation_manifest_is_refused_as_a_test_session(tmp_path):
    manifest = write_people(tmp_path / "train")
    held = write_people(tmp_path / "val", subjects=3)
    rows = sessions_config(manifest, validation_manifest=str(held))
    listed = rows.model_copy(update={"test_sessions": [_session(tmp_path / "val", "new")]})
    with pytest.raises(SplitLeakError):
        session_test_loader(_data(listed), 1)


def test_a_manifest_of_several_splits_is_refused(monkeypatch):
    records = [
        {"subject_id": str(i), "contrast": "T1", "primary_path": f"{i}.h5", "split_hint": hint}
        for i, hint in enumerate(("train", "val"))
    ]
    monkeypatch.setattr(index, "read_v1", lambda *a, **k: SimpleNamespace(records=records))
    with pytest.raises(ValueError, match="several splits"):
        index.sessions_from_manifest("m.json", ["T1"])
