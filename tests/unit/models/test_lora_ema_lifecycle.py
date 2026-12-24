"""SPEC-LIFECYCLE-001 F3 + C1: one LoRA owner, an FP32 EMA shadow, one release resolver.

Green tests characterise today's code (pinned with file:line); strict xfails plant the defects.
"""

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import spectramr
from spectramr.config.schemas.base import PEFTConfigSchema
from spectramr.infrastructure.distributed import peft_inject
from spectramr.infrastructure.inference import base_inference_strategy as bis
from spectramr.infrastructure.optimization.ema import ModelEma
from spectramr.infrastructure.training.builders.model_builder import ModelBuilder
from spectramr.models.lora import LoRAConv2d, LoRALinear

SRC = Path(spectramr.__file__).parent


def _line_of(rel: str, needle: str, near: int, tol: int = 15) -> int:
    """1-based line of ``needle`` in ``src/spectramr/<rel>``, asserted within ``tol`` of ``near``."""
    lines = (SRC / rel).read_text(encoding="utf-8").splitlines()
    hits = [i + 1 for i, text in enumerate(lines) if needle in text]
    assert hits, f"{rel}: {needle!r} is gone"
    assert any(abs(h - near) <= tol for h in hits), f"{rel}: {needle!r} moved to {hits}"
    return hits[0]


class _Qkv(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(8, 8)
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.qkv(x))


def _peft(method: str = "lora") -> PEFTConfigSchema:
    return PEFTConfigSchema(
        enabled=True, method=method, rank=2, alpha=4.0, target_modules=["qkv"], bias_mode="none"
    )


def _assert_merge_is_exact(layer: nn.Module, x: torch.Tensor) -> None:
    layer.eval()
    nn.init.normal_(layer.lora_B)
    unmerged = layer(x).detach().clone()
    layer.merge_weights()
    merged = layer(x).detach()
    worst = (merged - unmerged).abs().max().item()
    assert torch.allclose(merged, unmerged, atol=1e-5), f"merged != unmerged, max |diff|={worst}"


# ---- green: characterisation -------------------------------------------------------------------


def test_the_owned_linear_is_identity_at_zero_init() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 6)
    owned = LoRALinear(6, 10, r=2, lora_alpha=4)
    owned.eval()
    assert torch.allclose(owned(x), F.linear(x, owned.weight, owned.bias), atol=1e-6)


def test_lora_conv2d_without_rank_is_a_plain_conv() -> None:
    conv = LoRAConv2d(3, 4, (3, 3), r=0, padding=1)
    conv.eval()
    x = torch.randn(1, 3, 8, 8)
    assert torch.allclose(conv(x), F.conv2d(x, conv.weight, conv.bias, 1, 1), atol=1e-6)


def test_inject_peft_lora_routes_to_the_models_lora_owner_and_leaves_other_layers() -> None:
    model = _Qkv()
    peft_inject.inject_peft(model, _peft())
    assert type(model.qkv) is LoRALinear  # was peft_inject.LoRAAdapter before the election
    assert type(model.head) is nn.Linear


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_ema_shadow_follows_the_model_dtype_today(dtype: torch.dtype) -> None:
    ema = ModelEma(nn.Linear(4, 4).to(dtype))
    assert {p.dtype for p in ema.module.parameters()} == {dtype}  # ema.py:80 deepcopy


def test_ema_keeps_a_complex_parameter_complex() -> None:
    model = nn.Module()
    model.k = nn.Parameter(torch.zeros(2, 2, dtype=torch.complex64))
    assert ModelEma(model).module.k.dtype == torch.complex64


class _Strategy(SimpleNamespace):
    """Duck-typed ``self`` for ``BaseInferenceStrategy.load_checkpoint``."""


def _chosen_inference_part(monkeypatch, config: dict, has_ema: bool) -> str:
    seen: list[str] = []
    monkeypatch.setattr(bis, "_has_ema", lambda _path: has_ema)
    monkeypatch.setattr(bis, "weights", lambda _p, part, _m, **_k: seen.append(part))
    monkeypatch.setattr(bis, "unwrap_model", lambda m: m)
    monkeypatch.setattr(bis, "apply_checkpoint_quantization", lambda _m, _p: False)  # no file behind "x.pt"
    me = _Strategy(config=config, model=nn.Linear(1, 1))
    bis.BaseInferenceStrategy.load_checkpoint(me, "x.pt")
    return seen[0]


def test_reader_1_inference_prefers_ema_when_present_unless_use_ema_false(monkeypatch) -> None:
    _line_of("infrastructure/inference/base_inference_strategy.py", '.get("use_ema", True)', 290)
    assert _chosen_inference_part(monkeypatch, {}, True) == "ema"
    assert _chosen_inference_part(monkeypatch, {"use_ema": False}, True) == "generator"
    assert _chosen_inference_part(monkeypatch, {}, False) == "generator"


def test_reader_2_transfer_init_always_reads_generator() -> None:
    _line_of(
        "infrastructure/training/builders/model_builder.py",
        'weights(ckpt_path, "generator", generator, policy="overlap")',
        210,
    )


def test_reader_3_validation_always_swaps_the_shadow_in_when_it_exists() -> None:
    _line_of("pipelines/training/validation/setup.py", "pipeline.ema.module", 156)
    src = (SRC / "pipelines/training/validation/setup.py").read_text(encoding="utf-8")
    assert re.search(r"if not ema_active:\s+yield\s+return", src)  # no use_ema read anywhere
    assert "use_ema" not in src


def test_director_builds_ema_before_the_model_builder_injects_peft() -> None:
    src = (SRC / "infrastructure/training/builders/director.py").read_text(encoding="utf-8")
    assert src.index(".build_ema()") < src.index("model_builder.build()")  # director.py:118-120


def _builder(model: nn.Module, peft: PEFTConfigSchema) -> ModelBuilder:
    ema = SimpleNamespace(
        enabled=True,
        decay=0.99,
        warmup=False,
        enable_adaptive_ema=False,
        warmup_steps=0,
        initial_decay=0.0,
        final_decay=0.999,
    )
    config = SimpleNamespace(ema=ema, parallel=SimpleNamespace(peft=peft))
    builder = ModelBuilder(config, torch.device("cpu"))
    builder._models["generator"] = model
    return builder


def test_ema_is_built_before_peft_so_the_shadow_has_no_adapter_today() -> None:
    builder = _builder(_Qkv(), _peft())
    builder.build_ema()
    live = builder.build()["generator"]
    assert any("lora_A" in k for k in live.state_dict())
    assert not any("lora_A" in k for k in builder.ema.module.state_dict())


# ---- red: planted defects ----------------------------------------------------------------------


def test_merged_equals_unmerged_for_a_square_linear() -> None:
    torch.manual_seed(0)
    _assert_merge_is_exact(LoRALinear(8, 8, r=2, lora_alpha=4), torch.randn(3, 8))


def test_merged_equals_unmerged_for_a_non_square_linear() -> None:
    torch.manual_seed(0)
    _assert_merge_is_exact(LoRALinear(6, 10, r=2, lora_alpha=4), torch.randn(3, 6))


def test_merged_equals_unmerged_for_a_3x3_conv() -> None:
    torch.manual_seed(0)
    _assert_merge_is_exact(
        LoRAConv2d(3, 4, (3, 3), r=2, lora_alpha=4, padding=1), torch.randn(1, 3, 8, 8)
    )


def test_unmerge_restores_the_original_weights() -> None:
    layer = LoRALinear(8, 8, r=2, lora_alpha=4)
    layer.eval()
    nn.init.normal_(layer.lora_B)
    before = layer.weight.detach().clone()
    layer.merge_weights()
    layer.unmerge()
    assert torch.allclose(layer.weight, before, atol=1e-6)


def test_peft_inject_no_longer_defines_or_exports_a_second_lora_adapter() -> None:
    tree = ast.parse((SRC / "infrastructure/distributed/peft_inject.py").read_text("utf-8"))
    classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    init = (SRC / "infrastructure/distributed/__init__.py").read_text("utf-8")
    assert "LoRAAdapter" not in classes
    assert "LoRAAdapter" not in init


def test_inject_peft_lora_routes_to_the_models_lora_owner() -> None:
    model = _Qkv()
    peft_inject.inject_peft(model, _peft())
    assert type(model.qkv) is LoRALinear


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="SPEC-LIFECYCLE-001 C1")
def test_ema_shadow_of_a_half_model_is_float32_and_complex_stays_complex() -> None:
    model = nn.Linear(4, 4).half()
    model.k = nn.Parameter(torch.zeros(2, 2, dtype=torch.complex64))
    shadow = ModelEma(model).module
    assert shadow.weight.dtype == torch.float32
    assert shadow.k.dtype == torch.complex64


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="SPEC-LIFECYCLE-001 C1")
def test_ema_shadow_holds_the_adapters_when_peft_is_injected_first() -> None:
    builder = _builder(_Qkv(), _peft())
    builder.build_ema()
    builder.build()
    keys = list(builder.ema.module.state_dict())
    assert any("lora_A" in k for k in keys) and any("lora_B" in k for k in keys)
