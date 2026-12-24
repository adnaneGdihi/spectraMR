"""The fold and source-role fold moved out of ``loss_folding``."""

import torch

from spectramr.infrastructure.training.strategies.loss_folding_apply import (
    SOURCE_ROLE,
    TARGET_ROLE,
    fold_builder_image_losses,
)


def test_empty_env_losses_fold_to_none() -> None:
    pred = torch.zeros(1, 1, 2, 2)
    assert fold_builder_image_losses(None, {}, {}, pred, pred, {}, iteration=0) is None


def test_role_names() -> None:
    assert (TARGET_ROLE, SOURCE_ROLE) == ("target", "source")
