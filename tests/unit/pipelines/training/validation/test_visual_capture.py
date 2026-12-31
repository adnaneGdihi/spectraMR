"""The image preview forwards what the model measures, not the loaded input."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from spectramr.pipelines.training.validation.visual_capture import (
    capture_visual_samples,
    visual_capture_inputs,
)


class _Undersampling:
    env = SimpleNamespace(generator=torch.nn.Identity())

    def undersampled_input(self, input_batch, batch_context):
        return input_batch * (torch.arange(input_batch.shape[-1]) % 2)

    def _validation_forward(self, input_batch, batch_context):
        return input_batch


def test_the_preview_is_built_from_the_undersampled_input() -> None:
    x = torch.rand(2, 1, 8, 8) + 0.1

    preds, _, _ = capture_visual_samples(
        _Undersampling(), SimpleNamespace(), {}, x, torch.rand(2, 1, 8, 8), (0, 0), {}, None
    )

    assert torch.equal(preds, x * (torch.arange(8) % 2))


def test_a_volume_model_is_previewed_on_the_unfolded_batch() -> None:
    class _Strategy:
        env = SimpleNamespace(generator=SimpleNamespace(takes_volumes=True))

        def _prepare_validation_data(self, *_):
            raise AssertionError("folds depth into the batch")

    volume = torch.zeros(1, 1, 4, 4, 4)
    out, _, _ = visual_capture_inputs(_Strategy(), volume, volume, {})
    assert out.shape == volume.shape
