"""The repetition-kernel denoiser with a one-layer kernel child built from its node."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.kernel_prediction_denoiser import KernelPredictionDenoiser
from tests.utils.tiny_children import register_tiny

_WINDOW = 3


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)


def _model(**kwargs) -> KernelPredictionDenoiser:
    torch.manual_seed(0)
    return KernelPredictionDenoiser(
        8, 8, window_size=_WINDOW, kernel={"type": "_tiny_loose"}, **kwargs
    )


def _kspace(seed: int) -> torch.Tensor:
    return torch.randn(2, 8, 12, 12, generator=torch.Generator().manual_seed(seed))


def test_the_output_is_linear_in_the_input_for_a_fixed_kernel_source():
    model, source = _model(), _kspace(1)
    a, b = _kspace(2), _kspace(3)
    both = model(2.0 * a - b, kernel_source=source)
    assert both.shape == a.shape
    separate = 2.0 * model(a, kernel_source=source) - model(b, kernel_source=source)
    assert torch.allclose(both, separate, atol=1e-5)


def test_the_kernel_never_reads_the_input():
    model, source, x = _model(), _kspace(1), _kspace(2).requires_grad_()
    grad_at_x = torch.autograd.grad(model(x, kernel_source=source).sum(), x)[0]
    # A linear map has an input-independent Jacobian: the gradient at 3x equals the one at x.
    y = (3.0 * x.detach()).requires_grad_()
    assert torch.allclose(
        grad_at_x, torch.autograd.grad(model(y, kernel_source=source).sum(), y)[0], atol=1e-6
    )


def test_a_different_kernel_source_changes_the_output():
    model, x = _model(), _kspace(2)
    assert not torch.allclose(
        model(x, kernel_source=_kspace(1)), model(x, kernel_source=_kspace(4))
    )


def test_a_missing_or_misshapen_kernel_source_raises():
    model, x = _model(), _kspace(2)
    with pytest.raises(ValueError, match="kernel_source"):
        model(x)
    with pytest.raises(ValueError, match="does not match"):
        model(x, kernel_source=x[:, :6])


def test_unequal_channel_counts_raise():
    with pytest.raises(ValueError, match="equal out_channels"):
        KernelPredictionDenoiser(8, 4, kernel={"type": "_tiny_loose"})


def test_the_kernel_child_is_built_to_the_window_with_the_parent_forced_keys():
    model = _model()
    logits = _WINDOW * _WINDOW
    assert model.kernel_net.conv.in_channels == 8
    assert model.kernel_net.conv.out_channels == logits + logits % 2


def test_the_kernel_refuses_the_keys_the_parent_forces():
    for forced in ("feature_domain", "in_channels", "out_channels"):
        node = {"type": "_tiny_loose", "params": {forced: 1}}
        with pytest.raises(ValueError, match=rf"kernel\.params\.{forced} is set by the parent"):
            KernelPredictionDenoiser(8, 8, kernel=node)


def test_the_kernel_param_reaches_the_child_and_an_unknown_type_raises():
    model = KernelPredictionDenoiser(8, 8, kernel={"type": "_tiny_loose", "params": {"width": 6}})
    assert model.kernel_net.width == 6
    with pytest.raises(ValueError, match="not a registered model"):
        KernelPredictionDenoiser(8, 8, kernel={"type": "_nope"})
