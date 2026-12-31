"""The synthetic corpus of the plane integration tests and an arm's settings over it."""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tests.utils import h5_fixture as h5fx
from tests.utils.manifest_v1 import build_fastmri_brain_manifest

#: Slices, coils, height, width of each synthetic file.
S, C, H, W = 2, 2, 256, 256


def _rewrite(arm: Path, tmp_path: Path, train: Path, val: Path, **data_edits):
    cfg = yaml.safe_load(arm.read_text())
    cfg["data"].pop("datasets", None)  # the arm's corpus, replaced by ``source`` below
    cfg["data"]["source"] = {
        "root": str(tmp_path),
        "index_path": str(train),
        "validation_index_path": str(val),
    }
    cfg["data"].update(data_edits)
    cfg["training"]["output_dir"] = str(tmp_path / "out")
    cfg["logging"]["sinks"]["dir"] = str(tmp_path / "logs")
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _write_kspace(path: Path) -> None:
    rng = np.random.default_rng(zlib.crc32(path.name.encode()))
    k = rng.standard_normal((S, C, H, W)) + 1j * rng.standard_normal((S, C, H, W))
    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=k.astype(np.complex64))


def write_arm(arm: Path, tmp_path: Path, **data_edits: Any) -> Path:
    """``arm`` with its corpus replaced by three synthetic multi-coil files (two train, one val)
    and its outputs under ``tmp_path``; nothing else of the arm changes unless ``data_edits``
    names it."""
    train, val = (
        build_fastmri_brain_manifest(
            tmp_path / split,
            [(split, "AXT1", scan) for scan in scans],
            writer=_write_kspace,
            out=tmp_path / f"{split}.json",
        )
        for split, scans in (("train", ("6000001", "6000002")), ("val", ("6000003",)))
    )
    return _rewrite(arm, tmp_path, train, val, **data_edits)
