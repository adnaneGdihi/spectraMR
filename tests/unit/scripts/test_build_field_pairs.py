"""The command line that writes real field pairs and the record of the training people."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from torch import nn

from tests.fixtures.frozen_checkpoint import write_checkpoint

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "build_field_pairs", ROOT / "scripts" / "data" / "scanner_twin" / "build_field_pairs.py"
)
assert SPEC is not None and SPEC.loader is not None
script = importlib.util.module_from_spec(SPEC)
sys.modules["build_field_pairs"] = script
SPEC.loader.exec_module(script)


@pytest.fixture
def people(tmp_path):
    rows = [{"name": n, "t1w": "a", "t2w": "b", "labels": "c", "split": s}
            for n, s in (("p1", "train"), ("p2", "val"))]  # fmt: skip
    path = tmp_path / "people.json"
    path.write_text(json.dumps(rows))
    return ["--people", str(path)]


def test_the_flags_reach_the_writer(people, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(script, "write_field_pairs", lambda *a, **k: seen.update(k, a=a) or a[3])
    pose = [[1.0, 0, 0, 2.0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
    rows = [{"person": "p1", "contrast": c, "path": "s.nii", "pose": pose} for c in ("T1w", "T2w")]
    (tmp_path / "scans.json").write_text(json.dumps(rows))
    argv = [*people, "--scans", str(tmp_path / "scans.json"), "--contrast", "T1w", "--seed", "3",
            "--protocol", "hyperfine_rc8_axial", "--out", str(tmp_path), "--device", "cpu",
            "--distortion", "fitted"]  # fmt: skip
    script.main(argv)
    assert (seen["distortion"], seen["seed"], seen["partners"]) == ("fitted", 3, None)
    (scan,) = seen["a"][1]
    assert scan.contrast == "T1w" and scan.pose[0][3] == 2.0
    del rows[0]["pose"]
    (tmp_path / "scans.json").write_text(json.dumps(rows))
    with pytest.raises(SystemExit):
        script.main(argv)


def test_the_record_names_the_training_people_only(people, tmp_path):
    from spectramr.infrastructure.checkpointing.frozen import person_id

    checkpoint = write_checkpoint(tmp_path / "w.pt", nn.Linear(2, 2))
    (tmp_path / "partners.json").write_text(json.dumps({"p9": ["p1"]}))
    path = script.main([*people, "--record", str(checkpoint), "--dataset", "d",
                        "--converter", "gan", "--contrast", "T1w", "--protocol", "hyperfine_rc8_axial",
                        "--partners", str(tmp_path / "partners.json")])  # fmt: skip
    assert json.loads(path.read_text())["about"] == {
        "converter": "gan", "contrast": "T1w", "protocol": "hyperfine_rc8_axial",
    }  # fmt: skip
    assert set(json.loads(path.read_text())["people"]) == {person_id("d", p) for p in ("p1", "p9")}
    with pytest.raises(SystemExit):
        script.main([*people, "--record", str(checkpoint), "--dataset", "d"])
