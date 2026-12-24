"""One short CPU training epoch through ``run_training_pipeline`` with the director's loaders built
by ``build_dataloaders``: the ``dummy_reconstruction`` arm (a 1x1-conv model, 32x32 patches
from the plane queue) over the synthetic fastMRI files of the batch-parity test, staging off, its
run shortened and its outputs under ``tmp_path``; ``run.device: cpu`` is declared in the config.
Asserts a finite loss at every step, batches drawn from the plane loaders, the plane-spec and
loader-plan digests in the run provenance, and a written checkpoint."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

pytest.importorskip("spectramr_io")

import spectramr.data.plane as plane
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)
from tests.integration.plane._batches import write_arm

pytestmark = [pytest.mark.integration, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[3]
ARM = ROOT / "experiments/inprogress/dummy/dummy_reconstruction.yaml"
STEPS = 4  # one epoch: two files x 4 patches, batch 2


def _tiny_arm(tmp_path: Path) -> Path:
    path = write_arm(ARM, tmp_path, staging={"mode": "off"})
    cfg = yaml.safe_load(path.read_text())
    # Bootstrap resolves run.device (default cuda) before training.device.
    cfg.setdefault("run", {})["device"] = "cpu"
    cfg["training"].update(device="cpu", epochs=1, max_iterations=STEPS)
    cfg["checkpoint"]["save_interval"] = STEPS // 2
    cfg["validation"]["schedule"] = {"interval_steps": STEPS, "on_epoch": False}
    cfg["validation"]["visualization"] = {"enabled": False}
    cfg["logging"]["tracking"] = {"enabled": False}
    cfg["logging"]["intervals"]["log"] = 1
    cfg["reporting"]["enabled"] = False
    cfg["metrics"]["output_dir"] = str(tmp_path / "metrics")
    cfg["loss_logging"].update(csv_path=str(tmp_path / "loss_log.csv"), output_dir=str(tmp_path))
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_one_epoch_trains_on_plane_loaders(tmp_path, monkeypatch):
    from spectramr.config.settings import TrainingSettings
    from spectramr.core.execution_ledger import ExecutionLedger
    from spectramr.infrastructure.logging import provenance
    from spectramr.pipelines import run_training_pipeline
    from tests.fixtures.tiny_cpu_run import step_losses

    built, iterated, records = [], [], []
    build_plane, iterate = (
        DataPipelineDirector.build_dataloaders,
        plane.SubjectsLoader.__iter__,
    )

    def plane_build(self, *args, **kwargs):
        pair = build_plane(self, *args, **kwargs)
        built.append((self, pair))
        return pair

    monkeypatch.setattr(DataPipelineDirector, "build_dataloaders", plane_build)
    monkeypatch.setattr(
        plane.SubjectsLoader, "__iter__", lambda s: iterated.append(s) or iterate(s)
    )
    monkeypatch.setattr(provenance, "log_provenance", lambda prov, **_: records.append(prov))

    settings = TrainingSettings.from_yaml(_tiny_arm(tmp_path))
    assert settings.run.device == "cpu"
    ExecutionLedger.begin_run()
    run_training_pipeline(settings)

    (director, (train, val)), *_ = built
    assert isinstance(train, plane.SubjectsLoader) and isinstance(val, plane.SubjectsLoader)
    assert train in iterated and val in iterated
    losses = step_losses(Path(settings.training.output_dir))
    assert sorted(losses) == list(range(1, STEPS + 1))
    assert all(math.isfinite(v) for v in losses.values()), losses
    (split,) = [r["data_split"] for r in records if "data_split" in r]
    assert split["plane"]["plane_spec_digest"] == director.plane_spec.digest()
    assert split["loader_plan"]["digest"] == director.loader_plan.digest()
    checkpoints = list((Path(settings.training.output_dir) / "checkpoints").glob("*.safetensors"))
    assert checkpoints, "no checkpoint was written"
