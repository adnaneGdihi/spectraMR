"""Planted arms for ``scripts/diagnostics/knob_impact.py``: each must load and land in its K row."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import yaml

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "diagnostics" / "knob_impact.py"
_spec = importlib.util.spec_from_file_location("knob_impact", _SCRIPT)
knob_impact = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(knob_impact)

BASE = {
    "config_version": "1.0",
    "model": {"model_type": "standard_unet", "in_channels": 1, "out_channels": 1},
    "training": {"training_mode": "reconstruction", "epochs": 1},
    "optimization": {"optimizer_type": "adam", "learning_rate": 0.001},
    "logging": {"log_dir": "logs", "tensorboard_enabled": False},
    "data": {
        "dataset_type": "synthetic",
        "loader": {"batch_size": 2, "num_workers": 4},
        "sampling": {"patch_size": [16, 16, 1], "samples_per_volume": 2, "queue_length": 8},
    },
}


def _arm(tmp_path: Path, name: str, data: dict) -> dict:
    tree = copy.deepcopy(BASE)
    for block, values in data.items():
        if isinstance(values, dict) and isinstance(tree["data"].get(block), dict):
            tree["data"][block].update(values)
        else:
            tree["data"][block] = values
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(tree))
    row = knob_impact.load_one(path)
    assert row["status"] == "ok", row  # a planted arm that does not load proves nothing
    return row


def _counted(rows: list[dict], key: str) -> set[str]:
    summary = knob_impact.summarize(rows, examples=99)
    return {Path(p).stem for p in summary["predicates"][key]["examples"]}


K3 = "K3 train sampler shuffle false"


def test_route_follows_the_train_sampler(tmp_path: Path) -> None:
    plain = {"modes": {"train": {"sampler": {"type": "full"}}}}
    assert _arm(tmp_path, "queue", {})["record"]["route"] == "queue"
    assert _arm(tmp_path, "plain", plain)["record"]["route"] == "plain"


def test_k3_counts_shuffle_false_on_queue_route_only(tmp_path: Path) -> None:
    off = {"sampler": {"type": "uniform", "shuffle": False, "samples_per_volume": 2}}
    rows = [
        _arm(tmp_path, "queue_noshuffle", {"modes": {"train": off}}),
        _arm(tmp_path, "queue_shuffle", {}),
    ]
    assert _counted(rows, K3) == {"queue_noshuffle"}


def test_legacy_spelling_still_reads_as_explicit(tmp_path: Path) -> None:
    tree = copy.deepcopy(BASE)
    del tree["data"]["loader"]["num_workers"]
    tree["data"]["num_workers"] = 3
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(tree))
    row = knob_impact.load_one(path)
    assert row["status"] == "ok", row
    record = row["record"]
    assert record["loader"]["num_workers"] == 3 and "num_workers" in record["loader_set"]


def test_derived_train_mode_is_not_counted_as_declared(tmp_path: Path) -> None:
    rows = [_arm(tmp_path, "derived", {})]
    assert rows[0]["record"]["train_mode_declared"] is False
    assert _counted(rows, "K6 declares data.modes.train") == set()
