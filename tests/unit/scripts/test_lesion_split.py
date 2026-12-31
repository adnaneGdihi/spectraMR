"""The patient split of the lesion maps and the shape descriptors."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts/data/scanner_twin"))

from lesion_shapes import NAMES, auc, best_dice, describe  # ty: ignore[import-not-found]
from lesion_split import patient_of, split  # ty: ignore[import-not-found]


def test_a_patient_is_in_exactly_one_part():
    names = [f"P{p:03d}_slice_{s}.png" for p in range(10) for s in (50, 70)]
    parts = split(names, seed=0)
    patients = {k: {patient_of(n) for n in v} for k, v in parts.items()}
    assert [len(patients[k]) for k in ("train", "development", "heldout")] == [6, 2, 2]
    assert sorted(n for v in parts.values() for n in v) == sorted(names)
    assert not patients["train"] & patients["heldout"]


def test_descriptors_of_a_ring_and_two_pieces():
    y, x = torch.meshgrid(*(torch.arange(64),) * 2, indexing="ij")
    r = ((y - 20.0) ** 2 + (x - 20.0) ** 2).sqrt()
    second = ((y - 50.0) ** 2 + (x - 50.0) ** 2).sqrt() <= 4
    masks = torch.stack([(r <= 14) | second, r <= 10, r <= 5])[None]
    found = dict(zip(NAMES, describe(masks)[0], strict=True))
    assert found["pieces"] == 2 and found["core_pieces"] == 1
    assert found["enclosure"] == 1.0  # the core touches the rim only
    assert found["core_fraction"] < found["rim_fraction"] < 1
    assert np.isclose(best_dice(masks, masks)[0], 1.0)
    assert auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
