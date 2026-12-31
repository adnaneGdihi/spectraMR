"""A synthetic 4-D series and its sibling target served by the production loaders of a config."""

from __future__ import annotations

import json

import numpy as np
import torch
from scipy.ndimage import zoom

from spectramr.core import seeding
from spectramr.core.seeding import SeedPlan
from spectramr.data.index.manifest_v1 import write_v1
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from tests.unit.data.plane.project._head import head
from tests.unit.data.plane_spec._settings import make_settings
from tests.utils import nifti_fixture as nii

SIZE, SPACING = (32, 36, 30), 6.0
FRAMES = 4


def affine() -> np.ndarray:
    out = np.diag([SPACING] * 3 + [1.0])
    out[:3, 3] = -SPACING * (np.array(SIZE) - 1) / 2
    return out


def small_head(shift=(0.0, 0.0, 0.0), contrast=1.0) -> np.ndarray:
    """The head of ``_head`` on a 6 mm grid, ``(X, Y, Z)``."""
    return zoom(head(shift, contrast)[0][0].numpy(), 0.5, order=1).astype(np.float32)


def write_run(root, name, series, *, sidecar=None, table=None) -> None:
    """``series`` ``(T, X, Y, Z)`` as ``<name>.nii`` with the files a scanner puts beside it."""
    image = nii.Nifti1Image(np.moveaxis(np.asarray(series, np.float32), 0, -1), affine())
    nii.save(image, str(root / f"{name}.nii"))
    if sidecar is not None:
        (root / f"{name}.json").write_text(json.dumps(sidecar))
    if table is not None:
        (root / f"{name}.bval").write_text(" ".join(map(str, table[0])))
        rows = [" ".join(f"{v:.8f}" for v in row) for row in np.asarray(table[1]).T]
        (root / f"{name}.bvec").write_text("\n".join(rows))


def write_corpus(root, series, target, **beside) -> None:
    """Two subjects, one per side of the split."""
    for n in range(2):
        write_run(root, f"s{n}_bold", series, **beside)
        write_run(root, f"s{n}_bold_target", target)


def settings(root, transforms, **edits):
    base = {
        "data__dataset_type": "fmri",
        "data__source": {"root": str(root)},
        "data__split": {"validation_fraction": 0.5},
        "data__sampling": {"patch_size": list(SIZE), "samples_per_volume": 1, "queue_length": 2},
        "data__loader": {"batch_size": 1, "num_workers": 0},
        "data__fmri": {
            "enabled": True, "volume_glob": "*_bold.nii", "tr_seconds": 2.0,
            "phase_encode_axis": -2, "target_source": "sibling",
        },
        "data__processing__transforms": transforms,
    }  # fmt: skip
    return make_settings(**{**base, **edits})


def write_pairs(root, source, target) -> None:
    """Two subjects of ``source`` and ``target`` ``(X, Y, Z)`` under a manifest of pairs."""
    rows = []
    for n in range(2):
        for side, volume in (("lf", source), ("hf", target)):
            image = nii.Nifti1Image(np.asarray(volume, np.float32), affine())
            nii.save(image, str(root / f"s{n}_{side}.nii"))
        rows.append({
            "subject_id": f"s{n}", "path": f"s{n}_lf.nii", "target_path": f"s{n}_hf.nii",
            "contrast": "T1w_64mT", "target_contrast": "T1w_3T", "pairing_status": "paired",
            "field_strength": 0.064,
        })  # fmt: skip
    write_v1("manifest_from_pairs", root, "flat_nifti", rows, root / "pairs.json")


def paired_settings(root, transforms, **edits):
    """The ``nifti_paired`` route over :func:`write_pairs`."""
    paired = {
        "data__dataset_type": "nifti_paired",
        "data__source": {"root": str(root), "paired_manifest_path": str(root / "pairs.json")},
        "data__split": {"type": "random", "validation_fraction": 0.5},
        "data__coils": {"processing_mode": "rss"},
        "data__fmri": {},
    }
    return settings(root, transforms, **{**paired, **edits})


def loaders(monkeypatch, config) -> dict:
    """The train and the validation loader of ``config``."""
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan.for_data(config))
    train, val = DataPipelineDirector(config).build_dataloaders(num_workers=0)
    return {"train": train, "val": val}


def batches(monkeypatch, config) -> dict:
    """The first batch of each loader of ``config``."""
    return {role: next(iter(one)) for role, one in loaders(monkeypatch, config).items()}


def frames(volume) -> torch.Tensor:
    return torch.as_tensor(np.stack([np.asarray(volume)] * FRAMES))
