"""One small sample per volume or series step, as an item and as rows of a device batch."""

from __future__ import annotations

import numpy as np
import torch

from spectramr.data.plane.constants import INTENSITY
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from tests.unit.data.plane.project import _series_route as route

#: Declared name -> kwargs that act on :func:`sample`; ``{template}`` is filled by the caller.
STEPS = {
    "deface": {},
    "diffusion_motion_correction": {"kind": "rigid", "target": "follow"},
    "gibbs_unringing": {"images": ["input", "target"]},
    "n4_bias_correction": {"images": ["input", "target"], "field_from": "target"},
    "normalise_to_template": {"template": "{template}", "iterations": [2]},
    "series_motion_correction": {"target": "follow"},
    "slice_timing_correction": {
        "times": [round(k / 15, 3) for k in range(route.SIZE[2])], "slice_axis": 2, "tr_s": 2.0,
        "target": "follow",
    },
    "spatial_smoothing": {"fwhm_mm": 12.0, "images": ["input", "target"]},
    "susceptibility_unwarp": {},
}  # fmt: skip


def sample(name: str, n: int = 0) -> tuple[dict, dict]:
    """``(images, entries)`` of sample ``n`` for step ``name``; no two samples are alike."""
    one = np.roll(route.small_head() + 0.02, n, 1)
    frames = 3 if "series" in name or "motion" in name or "timing" in name else 1
    series = torch.as_tensor(
        np.stack([np.roll(one, k % 2, 0) * (1 + 0.1 * k) for k in range(frames)])
    )
    entries = {"file_id": f"f{n}"}
    if name == "susceptibility_unwarp":
        entries["phase_encode_axis"] = torch.tensor(-2)
    if name == "diffusion_motion_correction":
        entries["b_values"] = torch.tensor([0.0, 1000, 1000])
        entries["b_vectors"] = torch.tensor([[0.0, 0, 0], [0, 0.6, 0.8], [1, 0, 0]])
    return {"input": series, "target": 2 * torch.roll(series, 1, 2)}, entries


def subject(name: str, n: int = 0) -> Subject:
    images, entries = sample(name, n)
    held = {k: ScalarImage(tensor=v, affine=route.affine()) for k, v in images.items()}
    return Subject(**held, **entries)


def batch(name: str, rows: int = 2, device: str = "cpu") -> dict:
    """The same samples as the device chain holds them."""
    every = [sample(name, n) for n in range(rows)]
    at = torch.as_tensor(np.stack([route.affine()] * rows))
    out = {
        k: {
            "data": torch.stack([images[k] for images, _ in every]).to(device),
            "affine": at.clone(),
            "type": [INTENSITY] * rows,
        }
        for k in every[0][0]
    }
    for key, value in every[0][1].items():
        values = [entries[key] for _, entries in every]
        out[key] = torch.stack(values).to(device) if torch.is_tensor(value) else values  # ty: ignore[invalid-assignment]
    return out
