"""The cluster harness's plane pass (``nv_e2e.py``) on one fastMRI arm over synthetic files, run
as the shell runs it: one process per pass. The passes build one plan and one first batch. An arm
the plane refuses is recorded with the reason instead of ending the job."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("spectramr_io")

from tests.integration.plane import _batches

ROOT = Path(__file__).resolve().parents[3]
ARM = ROOT / "experiments/active/experiment_12_pinn_reconstruction.yaml"
NV = ROOT / "scripts/cluster/native_validation"
sys.path.insert(0, str(NV))
import nv_e2e as E  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.slow]
PASSES = (1, 2)


def _args(arm: Path, out: Path, run: int) -> list[str]:
    return [
        "--arm", str(arm), "--run", str(run), "--out", str(out),
        "--warmup", "0", "--batches", "1",
    ]  # fmt: skip


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("arm")
    arm = _batches.write_arm(ARM, tmp_path)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    for run in PASSES:
        command = [sys.executable, str(NV / "nv_e2e.py"), *_args(arm, tmp_path, run)]
        subprocess.run(command, cwd=ROOT, env=env, check=True, timeout=900)
    return [json.loads((tmp_path / f"e2e_plane_{r}.json").read_text()) for r in PASSES]


def test_the_passes_build_one_plan_and_one_first_batch(runs):
    assert all(r["backend"] == "plane" and r["plane_spec_digest"] for r in runs)
    assert len({r["plane_spec_digest"] for r in runs}) == 1
    assert len({r["first_batch_sha256"] for r in runs}) == 1
    assert runs[0]["first_batch_signature"]


def _measure(arm: Path, out: Path):
    return E.measure(E.argparse.Namespace(**{
        "arm": arm, "run": 1, "out": out, "seed": 1234, "warmup": 0, "batches": 1,
        "gpu": "", "cpu": "", "node": "",
    }))  # fmt: skip


def test_a_plane_refusal_is_recorded_with_its_reason(tmp_path, monkeypatch):
    from spectramr.core import seeding
    from spectramr.data.plane import director_build
    from spectramr.data.plane_spec.errors import PlaneRefused

    def refuse(*_a, **_k):
        raise PlaneRefused("loader", "planted", None, "planted refusal")

    monkeypatch.setattr(seeding, "_ACTIVE", seeding._ACTIVE)
    monkeypatch.setattr(director_build, "refuse_unserved", refuse)
    record = _measure(_batches.write_arm(ARM, tmp_path), tmp_path)
    assert "plane refused loader:planted" in record["plane_refused"]
    assert record["plane_spec_digest"] is None and record["backend"] == "plane"
