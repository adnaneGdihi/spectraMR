"""Synthetic NIfTI corpora for the plane batch-parity tests of the NIfTI routes: each writer puts
files under ``tmp_path`` and returns the ``data.source`` block an arm reads them through."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tests.utils import nifti_fixture as nii

#: Spatial shape of every synthetic volume: X, Y, depth.
SHAPE = (64, 64, 4)
SUBJECTS = ("01", "02", "03", "04", "05")
CONTRASTS = ("T1w", "T2w", "FLAIR")


def _volume(path: Path, seed: int, shape=SHAPE) -> str:
    x = np.random.default_rng(seed).random(shape, dtype=np.float32) * 100.0
    nii.save(nii.Nifti1Image(x, np.diag([1.0, 1.0, 2.0, 1.0])), path)
    return str(path)


def paired_source(tmp_path: Path) -> dict[str, Any]:
    """A v4 paired manifest of 64 mT -> 3 T pairs, one per subject and contrast."""
    records, seed = [], 0
    for subject in SUBJECTS:
        anat = tmp_path / f"sub-{subject}" / "anat"
        anat.mkdir(parents=True, exist_ok=True)
        for contrast in CONTRASTS:
            seed += 1
            records.append(
                {
                    "subject_id": subject,
                    "file_id": f"sub-{subject}_{contrast}",
                    "contrast": contrast,
                    "input_contrast": contrast,
                    "target_contrast": contrast,
                    "input_field": 0.064,
                    "target_field": 3.0,
                    "primary_path": _volume(anat / f"sub-{subject}_64mt_{contrast}.nii.gz", seed),
                    "target_path": _volume(
                        anat / f"sub-{subject}_3t_{contrast}.nii.gz", 100 + seed
                    ),
                    "pairing_status": "paired",
                    "split_hint": "val" if subject == SUBJECTS[-1] else "train",
                }
            )
    manifest = tmp_path / "paired.json"
    manifest.write_text(json.dumps({"manifest_version": "4.0", "records": records}))
    return {"root": str(tmp_path), "paired_manifest_path": str(manifest)}


def contrast_source(tmp_path: Path) -> dict[str, Any]:
    """A v4 paired manifest of T1w -> T2w pairs, one per subject, the contrast in each file name."""
    records = []
    for n, subject in enumerate(SUBJECTS):
        anat = tmp_path / f"sub-{subject}" / "anat"
        anat.mkdir(parents=True, exist_ok=True)
        records.append(
            {
                "subject_id": subject,
                "file_id": f"sub-{subject}",
                "input_field": 3.0,
                "target_field": 3.0,
                "primary_path": _volume(anat / f"sub-{subject}_T1w.nii.gz", n),
                "target_path": _volume(anat / f"sub-{subject}_T2w.nii.gz", 100 + n),
                "pairing_status": "paired",
                "split_hint": "val" if subject == SUBJECTS[-1] else "train",
            }
        )
    manifest = tmp_path / "contrast.json"
    manifest.write_text(json.dumps({"manifest_version": "4.0", "records": records}))
    return {"root": str(tmp_path), "paired_manifest_path": str(manifest)}


def volume_source(tmp_path: Path) -> dict[str, Any]:
    """A flat directory of one T1w volume per subject, read by the directory crawl."""
    for n, subject in enumerate(SUBJECTS):
        _volume(tmp_path / f"sub-{subject}_T1w.nii.gz", n)
    return {"root": str(tmp_path)}


def quantitative_source(tmp_path: Path) -> dict[str, Any]:
    """A maps-style quantitative manifest (``input_source: maps``): each subject's inputs are its
    PD/T1/T2 maps."""
    records = []
    for n, subject in enumerate(SUBJECTS):
        maps = {
            name: _volume(tmp_path / f"sub-{subject}_{name.upper()}map.nii.gz", 10 * n + k)
            for k, name in enumerate(("pd", "t1", "t2"))
        }
        records.append(
            {
                "subject_id": subject,
                "file_id": f"sub-{subject}",
                "input_paths": list(maps.values()),
                "map_paths": maps,
            }
        )
    manifest = tmp_path / "quantitative.json"
    manifest.write_text(json.dumps(records))
    return {"root": str(tmp_path), "index_path": str(manifest)}


def rewrite_arm(arm: Path, tmp_path: Path, source: dict[str, Any], **data_edits: Any) -> Path:
    """``arm`` reading ``source``, staging off and its outputs under ``tmp_path``; nothing else of
    the arm changes unless ``data_edits`` names it."""
    cfg = yaml.safe_load(arm.read_text())
    cfg["data"].pop("datasets", None)
    cfg["data"]["source"] = source
    cfg["data"]["staging"] = {"mode": "off"}
    cfg["data"].update(data_edits)
    cfg["training"]["output_dir"] = str(tmp_path / "out")
    cfg.setdefault("logging", {}).setdefault("sinks", {})["dir"] = str(tmp_path / "logs")
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path
