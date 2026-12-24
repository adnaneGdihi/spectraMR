"""Forward-pass, merge and unmerge behaviour of the LoRA layers in ``spectramr.models.lora``."""

import pickle

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.lora import LoRAConv2d, LoRALinear, inject_lora_adapters


def _adapted(layer: nn.Module) -> nn.Module:
    nn.init.normal_(layer.lora_A)
    nn.init.normal_(layer.lora_B)
    return layer.eval()


def _linear(i: int, o: int) -> LoRALinear:
    return _adapted(LoRALinear(i, o, r=2, lora_alpha=4))


def _conv(**kw) -> LoRAConv2d:
    return _adapted(LoRAConv2d(4, 6, kw.pop("kernel_size", (3, 3)), r=2, lora_alpha=4, **kw))


def _dense_conv_reference(c: LoRAConv2d, x: torch.Tensor) -> torch.Tensor:
    delta = (c.lora_B @ c.lora_A).view(c.weight.shape) * c.scaling
    return F.conv2d(x, c.weight + delta, c.bias, c.stride, c.padding, c.dilation, c.groups)


def test_linear_forward_matches_the_dense_merged_weight() -> None:
    layer, x = _linear(6, 10), torch.randn(3, 6)
    dense = F.linear(x, layer.weight + layer.lora_B @ layer.lora_A * layer.scaling, layer.bias)
    assert torch.allclose(layer(x), dense, atol=1e-5)


@pytest.mark.parametrize(
    "kw", [{"padding": 1}, {"kernel_size": 3, "padding": 1}, {"stride": 2}]
)
def test_conv_forward_matches_the_dense_merged_kernel(kw) -> None:
    c, x = _conv(**kw), torch.randn(2, 4, 8, 8)
    assert torch.allclose(c(x), _dense_conv_reference(c, x), atol=1e-5)


def test_conv_adapter_shapes_and_identity_at_init() -> None:
    c = LoRAConv2d(3, 4, (3, 3), r=2, lora_alpha=4, padding=1).eval()
    assert c.lora_A.shape == (2, 27) and c.lora_B.shape == (4, 2)
    x = torch.randn(1, 3, 8, 8)
    assert torch.allclose(c(x), F.conv2d(x, c.weight, c.bias, 1, 1), atol=1e-6)


@pytest.mark.parametrize("mk", [lambda: _linear(6, 10), lambda: _conv(padding=1)])
def test_merge_unmerge_roundtrip_and_idempotence(mk) -> None:
    layer = mk()
    x = torch.randn(2, 6) if isinstance(layer, LoRALinear) else torch.randn(2, 4, 8, 8)
    w0, y0 = layer.weight.detach().clone(), layer(x).detach()
    layer.merge_weights()
    layer.merge_weights()  # second call must not add the delta twice
    assert torch.allclose(layer(x), y0, atol=1e-5)
    layer.unmerge()
    layer.unmerge()
    assert torch.allclose(layer.weight, w0, atol=1e-6)
    assert torch.allclose(layer(x), y0, atol=1e-5)


def test_eval_and_train_return_the_module_for_chaining() -> None:
    for layer in (LoRALinear(4, 4, r=2), LoRAConv2d(2, 2, 3, r=2)):
        assert layer.eval() is layer
        assert layer.train() is layer


def test_zero_dropout_layers_are_picklable() -> None:
    layer = pickle.loads(pickle.dumps(LoRALinear(4, 4, r=2)))
    assert isinstance(layer, LoRALinear)


def test_dropout_is_applied_to_the_conv_adapter_branch() -> None:
    c = LoRAConv2d(4, 6, 3, r=2, lora_alpha=4, lora_dropout=0.9, padding=1)
    _adapted(c).train()
    x = torch.randn(2, 4, 8, 8)
    torch.manual_seed(0)
    a = c(x)
    torch.manual_seed(1)
    assert not torch.allclose(a, c(x))


def test_injected_conv_and_linear_run_a_forward_and_backward() -> None:
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Flatten(), nn.Linear(4 * 4 * 4, 2))
    assert inject_lora_adapters(model, target_modules=["0", "2"], rank=2, alpha=4) == 2
    model(torch.randn(1, 3, 4, 4)).sum().backward()
    assert model[0].lora_B.grad is not None and model[2].lora_B.grad is not None


def test_inject_rejects_a_non_positive_rank() -> None:
    with pytest.raises(ValueError, match="rank"):
        inject_lora_adapters(nn.Sequential(nn.Linear(2, 2)), target_modules=["0"], rank=0)


def test_grouped_conv_raises_naming_the_layer() -> None:
    with pytest.raises(ValueError, match="groups == 1"):
        LoRAConv2d(4, 6, 3, r=2, groups=2)
    model = nn.Sequential(nn.Conv2d(4, 6, 3, groups=2))
    with pytest.raises(ValueError, match="'0'"):
        inject_lora_adapters(model, target_modules=["0"], rank=2)
