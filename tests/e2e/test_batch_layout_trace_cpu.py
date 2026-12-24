"""The batch-layout check fires under the real ``spectramr train`` and lands in ``step0_trace.json``.

A 6-iteration dummy-model arm (a 1x1 conv) on synthetic data, on CPU, in a subprocess: the trace
must carry the route and the observed first batch for both the train and the validation phase.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.e2e, pytest.mark.slow]

REPO = Path(__file__).parents[2]


def _arm(tmp_path: Path, waived: dict[str, str]) -> Path:
    arm = yaml.safe_load(
        (REPO / "experiments/inprogress/dummy/dummy_reconstruction.yaml").read_text()
    )
    arm["training"]["device"] = "cpu"
    arm["training"]["output_dir"] = str(tmp_path / "out")
    arm["training"]["max_iterations"] = 6
    arm["logging"]["sinks"]["dir"] = str(tmp_path / "out" / "logs")
    arm.setdefault("run", {})["device"] = "cpu"
    data = arm["data"]
    data["dataset_type"] = "synthetic"
    data["source"] = {"root": str(tmp_path)}
    data["sampling"] = {
        "patch_size": [16, 16, 1],
        "num_synthetic_samples": 8,
        "samples_per_volume": 4,
        "queue_length": 8,
    }
    data["acquisition"] = {
        "phase_encode_axis": -1,
        "acquired_pe_lines": {"FLAIR": 198, "T1": 195, "T2": 195},
    }
    for k in ("volume_format", "slice_aware", "synthetic_samples", "staging"):
        data.pop(k, None)
    if waived:
        data["layout_check"] = {"expected_mismatches": waived}
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(arm))
    return path


def test_the_first_train_and_validation_batch_are_checked_in_a_real_run(tmp_path):
    waived = {"depth": "synthetic depth is a knob in this arm"}
    env = {
        **os.environ,
        "FORCE_CPU": "true",
        "SPECTRAMR_CACHE_ROOT": str(tmp_path / "cache"),
        "SPECTRAMR_SUPPRESS_CLINICAL_WARNING": "1",
    }
    run = subprocess.run(
        [sys.executable, "-m", "spectramr.cli", "train", "--config", str(_arm(tmp_path, waived))],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    traces = list((tmp_path / "out").rglob("step0_trace.json"))
    assert len(traces) == 1, run.stderr[-3000:]
    trace = json.loads(traces[0].read_text())
    for layout in (trace["train"]["batch_layout"], trace["validation"]["batch_layout"]):
        assert layout["route"] == "synthetic" and layout["status"] == "ok", layout
        assert layout["observed"]["input"]["shape"], layout
        assert layout["waived"] == waived
        assert set(layout["checks"]) >= {"rank", "depth", "keys"}
    assert trace["train"]["batch_layout"]["applied"] is not None
    provenance = list((tmp_path / "out").rglob("provenance.json"))
    assert provenance and "expected_mismatches" in provenance[0].read_text()
