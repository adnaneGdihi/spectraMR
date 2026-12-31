"""The images of a series refined together: only the regulariser joins them, item by item."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.volume_types import complex_to_channel_stacked
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.blocks.pipeline_stages import run_pipeline_stages
from spectramr.models.generators.unrolled_reconstruction_generator import (
    UnrolledReconstructionGenerator,
)

ITEMS, IMAGES, N = 2, 3, 16


def _model(joint: int | None) -> UnrolledReconstructionGenerator:
    torch.manual_seed(0)
    return UnrolledReconstructionGenerator(
        in_channels=2, out_channels=2, image_size=(N, N), num_cascades=2, features=4,
        num_coils=1, residual=True, output_activation="none", joint_images=joint,
    ).eval()  # fmt: skip


def _inputs() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    x = torch.randn(ITEMS * IMAGES, 2, N, N, generator=torch.Generator().manual_seed(1))
    mask = torch.zeros(ITEMS * IMAGES, 1, N, N)
    for i in range(ITEMS * IMAGES):
        mask[i, ..., i % 2 :: 2] = 1.0
    kspace = complex_to_channel_stacked(fft2c(torch.complex(x[:, :1], x[:, 1:])) * mask)
    return x, {"kspace_measured": kspace, "mask": mask}


@pytest.mark.parametrize(("joint", "reached"), [(None, {1}), (IMAGES, {0, 1, 2})])
def test_an_image_reaches_the_others_of_its_item_and_of_no_other(joint, reached):
    model, (x, given) = _model(joint), _inputs()
    for weight in model.regularization_blocks.parameters():  # its last layer starts at zero
        torch.nn.init.normal_(weight, std=0.1)
    changed = x.clone()
    changed[1] += 0.5
    with torch.no_grad():
        moved = (model(changed, **given) - model(x, **given)).abs().amax((1, 2, 3))
    assert {i for i, m in enumerate(moved.tolist()) if m > 0} == reached


def test_the_stages_of_a_pipeline_join_the_same_images():
    model, (x, given) = _model(IMAGES), _inputs()
    with torch.no_grad():
        assert torch.equal(
            run_pipeline_stages(model.pipeline_stages(2), x, **given), model(x, **given)
        )


def test_the_option_unset_leaves_the_weights_as_they_were():
    alone, joined = _model(None).state_dict(), _model(IMAGES).state_dict()
    first = "regularization_blocks.0.model.0.weight"
    assert alone[first].shape[1] == 2 and joined[first].shape[1] == 2 * IMAGES
    assert alone.keys() == joined.keys()


@pytest.mark.parametrize("joint", [1, 0, True, 2.0, "3"])
def test_planted_a_count_that_joins_nothing_is_refused(joint):
    with pytest.raises(ValueError, match="joint_images must be an int >= 2"):
        _model(joint)


def test_planted_a_batch_of_no_whole_items_is_refused():
    model, (x, given) = _model(IMAGES), _inputs()
    with pytest.raises(ValueError, match="joint_images: 3 does not divide the 5 images"):
        model(x[:5], **{k: v[:5] for k, v in given.items()})
