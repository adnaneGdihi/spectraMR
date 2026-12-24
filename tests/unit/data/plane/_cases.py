"""Shared inputs for the plane tests: the golden cases' subject and fingerprint, and the frozen
oracle."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from tests.unit.data.plane._frozen_twin import is_twin, twin_input  # noqa: E402

SHAPE = (1, 24, 20, 16)
_GOLDENS = Path(__file__).parents[3] / "contracts" / "torchio_api" / "torchio_output_goldens.json"
GOLDENS = json.loads(_GOLDENS.read_text())["cases"]


def subject(tio, shape=SHAPE, seed: int = 0):
    """The golden cases' subject (``tests/contracts/torchio_api/_output_cases.py::_subject``)."""
    if is_twin(tio):
        return twin_input(lambda: subject(plane, shape, seed))
    g = torch.Generator().manual_seed(seed)
    image = torch.rand(shape, generator=g)
    return tio.Subject(
        image=tio.ScalarImage(tensor=image),
        label=tio.LabelMap(tensor=(image > 0.6).float()),
        weight=tio.LabelMap(tensor=(image > 0.3).float()),
    )


def fingerprint(tensor: torch.Tensor) -> dict:
    flat = tensor.detach().reshape(-1).double()
    index = torch.linspace(0, flat.numel() - 1, min(16, flat.numel())).long()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sum": flat.sum().item(),
        "abs_sum": flat.abs().sum().item(),
        "probes": flat[index].tolist(),
    }


def matches_golden(name: str, tensors: list[torch.Tensor]) -> bool:
    for got, want in zip(map(fingerprint, tensors), GOLDENS[name], strict=True):
        if got["shape"] != want["shape"] or got["dtype"] != want["dtype"]:
            return False
        for key in ("sum", "abs_sum", "probes"):
            scale = float(np.prod(want["shape"])) if key != "probes" else 1.0
            if not np.allclose(got[key], want[key], rtol=1e-5, atol=1e-6 * max(1.0, scale)):
                return False
    return True


def oracle_history(volumes, build, seed: int = 11):
    """The frozen ``data/volumes`` output and history of ``build(volumes)`` on the golden subject."""
    torch.manual_seed(seed)
    out = build(volumes)(subject(volumes))
    return out, out.applied_transforms


__all__ = [
    "GOLDENS",
    "SHAPE",
    "fingerprint",
    "matches_golden",
    "oracle_history",
    "plane",
    "subject",
]
