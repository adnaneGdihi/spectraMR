"""The snapshot session's loader trace over the plane loaders ``build_dataloaders`` returns for an
M4Raw arm: the dataset stages reach the trace before the transform chain's, on both roles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("spectramr_io")

from spectramr.core.snapshot_trace import SnapshotTrace, active
from spectramr.infrastructure.training.snapshot.loader_trace import trace_sample
from tests.utils import h5_fixture as h5fx
from tests.utils.manifest_v1 import build_m4raw_manifest

ROOT = Path(__file__).resolve().parents[3]
ARM = ROOT / "experiments/inprogress/exp_11_variant/exp11v_11b_diff_varnet.yaml"
#: Slices, coils, height, width of each synthetic repetition.
SHAPE = (2, 4, 256, 256)


def write_arm(tmp_path: Path, shape: tuple[int, ...] = SHAPE) -> Path:
    """``ARM`` over synthetic T1 groups of three repetitions (two train, one val), staging off."""
    rng = np.random.default_rng(0)

    def write(path: Path) -> None:
        k = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        with h5fx.File(path, "w") as f:
            f.create_dataset("kspace", data=k.astype(np.complex64))

    def manifest(side: str, sessions: list[str]) -> str:
        files = [("train", s, "T1", r) for s in sessions for r in (1, 2, 3)]
        return str(build_m4raw_manifest(tmp_path / side, files, writer=write))

    cfg = yaml.safe_load(ARM.read_text())
    cfg["data"].pop("datasets", None)
    cfg["data"]["source"] = {
        "root": str(tmp_path),
        "index_path": manifest("train", ["2022000001", "2022000002"]),
        "validation_index_path": manifest("val", ["2022000003"]),
    }
    cfg["data"]["staging"] = {"mode": "off"}
    cfg["training"]["output_dir"] = str(tmp_path / "out")
    cfg["logging"]["sinks"]["dir"] = str(tmp_path / "logs")
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_the_loader_trace_holds_the_m4raw_stages(tmp_path, monkeypatch):
    from spectramr.config.settings import TrainingSettings
    from spectramr.core import seeding
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path / "cache"))
    settings = TrainingSettings.from_yaml(write_arm(tmp_path))
    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan.for_data(settings))
    loaders = DataPipelineDirector(settings).build_dataloaders()
    for phase, loader in zip(("train", "val"), loaders, strict=True):
        trace = SnapshotTrace(phase=phase, step=3)
        with active(trace):
            trace_sample(trace, loader.dataset, 0, seed=3)
        trace.settle()
        names = [s.name for s in trace.stages]
        assert names[:2] == ["m4raw_repetitions", "m4raw_input_and_target"], phase
        assert "dataset_output" in names[2:], phase
        reps, built = trace.stages[:2]
        assert [k for k in reps.tensors if k.startswith("rep")] == ["rep0", "rep1", "rep2"]
        assert {tuple(reps.tensors[f"rep{r}"].shape) for r in range(3)} == {SHAPE[1:]}
        assert reps.params["input_repetition"] == 0 and len(reps.params["files"]) == 3
        assert built.params["target_mode"] == settings.data.target_mode
