"""A loss that needs an answer is left out of the batches marked as lacking it."""

from types import SimpleNamespace

import pytest
import torch

from spectramr.models.losses.answers import absent_answers
from spectramr.models.losses.lesion_weighted_loss import LesionWeightedLoss
from spectramr.models.losses.physics_losses import DifferentiableFourierBridge


def test_only_a_marked_absence_leaves_a_loss_out():
    lesion = LesionWeightedLoss()
    assert absent_answers(lesion, {"lesion_mask": False}) == ["lesion_mask"]
    assert absent_answers(lesion, {"lesion_mask": True}) == []
    assert absent_answers(lesion, None) == []  # no marker: the loss runs, and raises itself
    assert absent_answers(torch.nn.L1Loss(), {"lesion_mask": False}) == []
    assert absent_answers(LesionWeightedLoss(require_mask=False), {"lesion_mask": False}) == []
    bridged = DifferentiableFourierBridge(lesion)
    assert absent_answers(bridged, {"lesion_mask": False}) == ["lesion_mask"]


def test_a_marker_that_does_not_name_the_answer_is_refused():
    with pytest.raises(ValueError, match="does not say whether it has"):
        absent_answers(LesionWeightedLoss(), {})
    assert absent_answers(SimpleNamespace(), {}) == []
