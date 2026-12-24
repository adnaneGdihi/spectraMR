"""The synthetic corpus of the plane integration tests and an arm's settings over it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tests.utils import h5_fixture as h5fx

#: Slices, coils, height, width of each synthetic file.
S, C, H, W = 2, 2, 256, 256


def _manifest(path: Path, root: Path, names: list[str], shape) -> str:
    records = [{"relative_path": f"{n}.h5", "file_id": n, "shape": list(shape)} for n in names]
    path.write_text(json.dumps({"data_root": str(root), "records": records}))
    return str(path)


def _rewrite(arm: Path, tmp_path: Path, train: list[str], val: list[str], shape, **data_edits):
    cfg = yaml.safe_load(arm.read_text())
    cfg["data"].pop("datasets", None)  # the arm's corpus, replaced by ``source`` below
    cfg["data"]["source"] = {
        "root": str(tmp_path),
        "index_path": _manifest(tmp_path / "train.json", tmp_path, train, shape),
        "validation_index_path": _manifest(tmp_path / "val.json", tmp_path, val, shape),
    }
    cfg["data"].update(data_edits)
    cfg["training"]["output_dir"] = str(tmp_path / "out")
    cfg["logging"]["sinks"]["dir"] = str(tmp_path / "logs")
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def write_arm(arm: Path, tmp_path: Path, **data_edits: Any) -> Path:
    """``arm`` with its corpus replaced by three synthetic multi-coil files (two train, one val)
    and its outputs under ``tmp_path``; nothing else of the arm changes unless ``data_edits``
    names it."""
    rng = np.random.default_rng(0)
    names = [f"file_{i}" for i in range(3)]
    for name in names:
        k = rng.standard_normal((S, C, H, W)) + 1j * rng.standard_normal((S, C, H, W))
        with h5fx.File(tmp_path / f"{name}.h5", "w") as f:
            f.create_dataset("kspace", data=k.astype(np.complex64))
    return _rewrite(arm, tmp_path, names[:2], names[2:], (S, C, H, W), **data_edits)


#: Slices, coils, height, width of each synthetic M4Raw repetition.
M4RAW = (2, 4, 256, 256)


def write_m4raw_arm(arm: Path, tmp_path: Path, **data_edits: Any) -> Path:
    """``arm`` over synthetic M4Raw repetition groups (``<patient>_<contrast><rep>.h5``): two
    train groups and one validation group of three T1 repetitions each."""
    from tests.unit.data.plane.datasets.test_m4raw import _write

    groups = {"train": ("1001", "1002"), "val": ("1003",)}
    names: dict[str, list[str]] = {"train": [], "val": []}
    for seed, (split, patient, rep) in enumerate(
        (s, p, r) for s, ps in groups.items() for p in ps for r in (1, 2, 3)
    ):
        names[split].append(f"{patient}_T1{rep:02d}")
        _write(tmp_path / f"{names[split][-1]}.h5", seed, shape=M4RAW)
    return _rewrite(arm, tmp_path, names["train"], names["val"], M4RAW, **data_edits)
