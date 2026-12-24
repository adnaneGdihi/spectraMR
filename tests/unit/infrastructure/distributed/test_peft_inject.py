"""Tests for the PEFT (LoRA) injector (PR-14)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from spectramr.config.schemas.base import PEFTConfigSchema
from spectramr.infrastructure.distributed.peft_inject import inject_peft
from spectramr.models.lora import LoRALinear


class _TwoLinears(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(8, 8)
        self.proj = nn.Linear(8, 8)
        self.unrelated = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.qkv(x))


def test_injected_lora_is_identity_at_init_and_freezes_base() -> None:
    """B is initialised to zero, so the adapted layer equals the base layer at init."""
    model = _TwoLinears()
    x = torch.randn(2, 8)
    before = model(x)
    cfg = PEFTConfigSchema(enabled=True, method="lora", rank=2, alpha=4.0, target_modules=["qkv"])
    inject_peft(model, cfg)
    assert torch.allclose(model(x), before, atol=1e-6)
    assert not model.qkv.weight.requires_grad
    assert model.qkv.lora_A.requires_grad
    assert model.qkv.lora_B.requires_grad


def test_inject_peft_replaces_target_modules() -> None:
    cfg = PEFTConfigSchema(
        enabled=True,
        method="lora",
        rank=2,
        alpha=4.0,
        target_modules=["qkv", "proj"],
        bias_mode="none",
    )
    model = _TwoLinears()
    inject_peft(model, cfg)
    # qkv and proj are LoRALinear; unrelated is still a plain Linear.
    assert isinstance(model.qkv, LoRALinear)
    assert isinstance(model.proj, LoRALinear)
    assert isinstance(model.unrelated, nn.Linear)


def test_inject_peft_disabled_is_noop() -> None:
    cfg = PEFTConfigSchema(enabled=False)
    model = _TwoLinears()
    inject_peft(model, cfg)
    assert isinstance(model.qkv, nn.Linear)


def test_inject_peft_bitfit_unfreezes_only_biases() -> None:
    cfg = PEFTConfigSchema(enabled=True, method="bitfit")
    model = _TwoLinears()
    inject_peft(model, cfg)
    for n, p in model.named_parameters():
        if "bias" in n:
            assert p.requires_grad, f"bias {n} should be trainable"
        else:
            assert not p.requires_grad, f"weight {n} should be frozen"


def test_lora_rejects_zero_rank() -> None:
    cfg = PEFTConfigSchema.model_construct(
        enabled=True,
        method="lora",
        rank=0,
        alpha=4.0,
        dropout=0.0,
        target_modules=["qkv"],
        bias_mode="none",
    )
    with pytest.raises(ValueError, match="rank"):
        inject_peft(_TwoLinears(), cfg)


class _UNetLike(nn.Module):
    """A backbone with ordinary layers whose paths contain ``.up.`` and ``.down.``."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.ModuleDict({"down": nn.ModuleList([nn.Linear(8, 8)])})
        self.decoder = nn.ModuleDict({"up": nn.ModuleList([nn.Linear(8, 8)])})
        self.qkv = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.qkv(self.decoder["up"][0](self.encoder["down"][0](x)))


def _trainable(model: nn.Module) -> set[str]:
    return {n for n, p in model.named_parameters() if p.requires_grad}


def test_backbone_layers_with_up_or_down_in_their_path_stay_frozen() -> None:
    """Planted: the substring match unfroze ``decoder.up.0`` and ``encoder.down.0``, so a
    LoRA run silently trained part of the backbone."""
    model = _UNetLike()
    cfg = PEFTConfigSchema(enabled=True, method="lora", rank=2, alpha=4.0, target_modules=["qkv"])
    inject_peft(model, cfg)
    trainable = _trainable(model)
    assert trainable == {"qkv.lora_A", "qkv.lora_B"}, trainable


def test_adapter_method_trains_only_the_bottleneck_not_a_backbone_up_layer() -> None:
    model = _UNetLike()
    cfg = PEFTConfigSchema(enabled=True, method="adapter", rank=4, target_modules=["qkv"])
    inject_peft(model, cfg)
    trainable = _trainable(model)
    assert trainable == {"qkv.down.weight", "qkv.down.bias", "qkv.up.weight", "qkv.up.bias"}


def test_prefix_method_trains_only_the_prefix() -> None:
    model = _UNetLike()
    cfg = PEFTConfigSchema(enabled=True, method="prefix_tuning", rank=4, target_modules=["qkv"])
    inject_peft(model, cfg)
    assert _trainable(model) == {"qkv.prefix"}


def test_bitfit_still_trains_only_biases() -> None:
    model = _UNetLike()
    cfg = PEFTConfigSchema(enabled=True, method="bitfit", rank=2, target_modules=["qkv"])
    inject_peft(model, cfg)
    assert _trainable(model) == {n for n, _ in model.named_parameters() if n.endswith("bias")}
