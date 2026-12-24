"""The plane mixed-modality collate composes plane strategies as the owner composes its own."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.collation import strategies as owner
from spectramr.data.plane.collation import image, sequence
from spectramr.data.plane.collation.mixed import MixedModalityCollateStrategy
from tests.unit.data.plane.collation._same import assert_same, raised


def test_each_modality_is_collated_by_its_strategy():
    batch = [
        {"image": torch.rand(1, 4, 4), "sequence": torch.arange(k + 2.0), "other": k}
        for k in range(3)
    ]
    got = MixedModalityCollateStrategy(
        {
            "image": image.ImageCollateStrategy(),
            "sequence": sequence.SequenceCollateStrategy(),
            "absent": None,
        }
    ).collate(batch)
    want = owner.MixedModalityCollateStrategy(
        {
            "image": owner.ImageCollateStrategy(),
            "sequence": owner.SequenceCollateStrategy(),
            "absent": None,
        }
    ).collate(batch)
    assert_same(got, want)
    empty = MixedModalityCollateStrategy({}).collate
    assert raised(empty, []) == raised(owner.MixedModalityCollateStrategy({}).collate, [])
    with pytest.raises(KeyError):
        MixedModalityCollateStrategy({"image": image.ImageCollateStrategy()}).collate(
            [batch[0], {"other": 1}]
        )
