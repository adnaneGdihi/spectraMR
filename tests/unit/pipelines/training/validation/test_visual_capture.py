"""The image preview forwards what the model measures, not the loaded input."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from spectramr.pipelines.training.validation.visual_capture import capture_visual_samples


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
