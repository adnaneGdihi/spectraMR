"""SPEC-LIFECYCLE-001 F5/C1: planted violations for ``BaseInferenceStrategy.forward_tensor``.

Both plants are green: ``forward_tensor`` exists and ``infer`` calls it under no_grad.
"""

import pytest
import torch
from torch import nn

from spectramr.config.schemas.enums import TrainingModeTypes
from spectramr.infrastructure.inference.base_inference_strategy import BaseInferenceStrategy


class _Counting(BaseInferenceStrategy):
    def __init__(self, model):
        super().__init__(model, torch.device("cpu"), {})
        self.postprocess_calls = 0

    @property
    def training_mode(self) -> TrainingModeTypes:
        return TrainingModeTypes.reconstruction

    def preprocess_input(self, input_tensor, **kwargs):
        return input_tensor

    def run_inference(self, input_tensor, **kwargs):
        return self.model(input_tensor)

    def postprocess_output(self, output_tensor, **kwargs):
        self.postprocess_calls += 1
        return output_tensor.detach().cpu()


def test_forward_tensor_keeps_the_autograd_graph():
    strategy = _Counting(nn.Linear(3, 3))
    out = strategy.forward_tensor(torch.randn(2, 3))
    assert out.requires_grad and out.grad_fn is not None


def test_forward_tensor_stops_before_postprocess_output():
    strategy = _Counting(nn.Linear(3, 3))
    strategy.forward_tensor(torch.randn(2, 3))
    assert strategy.postprocess_calls == 0


def test_infer_routes_through_forward_tensor_under_no_grad():
    strategy = _Counting(nn.Linear(3, 3))
    seen = []
    real = strategy.forward_tensor

    def spy(x, **kw):
        out = real(x, **kw)
        seen.append(out.requires_grad)
        return out

    strategy.forward_tensor = spy
    out = strategy.infer(torch.randn(2, 3), measured_kspace=None, kspace_scale=None)
    assert seen == [False] and strategy.postprocess_calls == 1 and not out.requires_grad


class _TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 1, 1)

    def forward(self, x, mask=None, contrast_id=None):
        return self.conv(x)


def _strategies():
    from spectramr.infrastructure.inference.gan_inference_strategy import GANInferenceStrategy
    from spectramr.infrastructure.inference.geomamba_ulf_inference_strategy import (
        GeoMambaULFInferenceStrategy,
    )
    from spectramr.infrastructure.inference.reconstruction_inference_strategy import (
        ReconstructionInferenceStrategy,
    )

    return [ReconstructionInferenceStrategy, GANInferenceStrategy, GeoMambaULFInferenceStrategy]


@pytest.mark.parametrize("cls_index", [0, 1, 2])
def test_forward_tensor_is_differentiable_and_infer_is_bit_identical(cls_index):
    torch.manual_seed(0)
    model = _TinyNet().eval()
    x = torch.randn(1, 1, 2, 4, 4)
    strategy = _strategies()[cls_index](model, torch.device("cpu"), {})
    out = strategy.forward_tensor(x)
    assert out.requires_grad and out.grad_fn is not None
    with torch.no_grad():
        reference = model(x)
    inferred = strategy.infer(x)
    assert not inferred.requires_grad
    expected = reference.detach().cpu()
    if cls_index == 1:  # GAN postprocess maps [-1, 1] to [0, 1]
        expected = torch.clamp((expected + 1.0) / 2.0, 0.0, 1.0)
    assert torch.equal(inferred, expected)
