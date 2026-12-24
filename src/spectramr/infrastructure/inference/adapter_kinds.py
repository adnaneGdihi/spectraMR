"""Adapter kinds of the F11 bank (SPEC-LIFECYCLE-001): the registry, the LoRA kind, the adapter file.

``lora`` is the only kind; its tensors are ``lora_A``/``lora_B`` of the LoRA owner
(``models/lora.py``), found through the ``lora`` parameter role, and a swap is that owner's
``unmerge`` then ``merge_weights``. An adapter file is a RunState whose ``models["adapter"]`` holds
those tensors and whose manifest names the scan group it was trained for.

Cost: ``extract``/``write_adapter`` host-side once per adapter; ``swap`` one tensor copy plus one
rank-r matmul per LoRA layer, on the layer's device, with no host sync.
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from spectramr.config.schemas.adapter_bank import AdapterKey
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from spectramr.models.lora import LoRALayer, inject_lora_adapters
from spectramr.models.param_roles import resolve_param_role

__all__ = [
    "ADAPTER_KINDS",
    "adapter_kind",
    "key_of",
    "read_adapter",
    "register_adapter_kind",
    "write_adapter",
]

ADAPTER_KINDS: dict[str, type] = {}


def register_adapter_kind(name: str) -> Callable[[type], type]:
    """Register ``cls`` under ``name``; a duplicate name raises."""

    def decorate(cls: type) -> type:
        if name in ADAPTER_KINDS:
            raise ValueError(f"adapter kind {name!r} is already registered.")
        cls.name = name  # type: ignore[attr-defined]
        ADAPTER_KINDS[name] = cls
        return cls

    return decorate


def adapter_kind(name: str) -> type:
    """The class registered as ``name``; an unknown name raises listing the registered ones."""
    if name not in ADAPTER_KINDS:
        raise ValueError(f"unknown adapter kind {name!r}; registered: {sorted(ADAPTER_KINDS)}")
    return ADAPTER_KINDS[name]


@register_adapter_kind("lora")
class LoraAdapterKind:
    """LoRA adapters of one model: uniform rank and alpha, one ``lora_A``/``lora_B`` pair a layer."""

    @staticmethod
    def layers(model: nn.Module) -> dict[str, LoRALayer]:
        classes = resolve_param_role("lora")
        return {
            n: m
            for n, m in model.named_modules()
            if isinstance(m, classes) and getattr(m, "r", 0) > 0
        }

    @classmethod
    def extract(cls, model: nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        layers = cls.layers(model)
        if not layers:
            raise ValueError(f"{type(model).__name__} has no LoRA layer to take an adapter from")
        shapes = {(m.r, m.lora_alpha) for m in layers.values()}
        if len(shapes) != 1:
            raise ValueError(f"adapter layers differ in (rank, alpha): {sorted(shapes)}")
        alpha = next(iter(shapes))[1]
        tensors = {
            f"{n}.{p}": getattr(m, p).detach().clone()
            for n, m in layers.items()
            for p in m.ROLE_PARAMS
        }
        return tensors, {"kind": "lora", "lora_alpha": int(alpha)}

    @classmethod
    def attach(
        cls, model: nn.Module, tensors: Mapping[str, torch.Tensor], spec: Mapping[str, Any]
    ) -> dict[str, LoRALayer]:
        """The model's LoRA layers; injects them from the adapter's names when there are none."""
        layers = cls.layers(model)
        names = sorted({k.rsplit(".", 1)[0] for k in tensors})
        if not layers:
            rank = next(t.shape[0] for k, t in tensors.items() if k.endswith(".lora_A"))
            inject_lora_adapters(
                model, target_modules=names, rank=rank, alpha=int(spec["lora_alpha"])
            )
            layers = cls.layers(model)
        if sorted(layers) != names:
            raise ValueError(
                f"adapter targets {names} but the model's LoRA layers are {sorted(layers)}"
            )
        return layers

    @staticmethod
    @torch.no_grad()
    def swap(layers: Mapping[str, LoRALayer], tensors: Mapping[str, torch.Tensor]) -> None:
        for name, layer in layers.items():
            layer.unmerge()
            for p in layer.ROLE_PARAMS:
                getattr(layer, p).copy_(tensors[f"{name}.{p}"])
            layer.merge_weights()


def write_adapter(
    path: str | Path,
    model: nn.Module,
    key: AdapterKey,
    *,
    manifest: Mapping[str, Any],
    kind: str = "lora",
) -> Path:
    """Write ``model``'s adapter as a checkpoint whose ``lifecycle.adapter_key`` is ``key``.

    ``manifest`` is the run's own manifest; its lifecycle section gets the key and nothing else.
    """
    tensors, spec = adapter_kind(kind).extract(unwrap_model(model))
    lifecycle = {"stage": "adapt", "parents": [], "history": [], **manifest.get("lifecycle", {})}
    lifecycle["adapter_key"] = key.model_dump_json()
    path = Path(path)
    meta = build_meta(
        role="step",
        reason="periodic",
        epoch=0,
        step=0,
        fmt=path.suffix.removeprefix("."),
        topology={"world_size": 1, "parallel_strategy": "none"},
        manifest={**manifest, "lifecycle": lifecycle},  # type: ignore[typeddict-item]
    )
    codecs.write(path, {"meta": meta, "models": {"adapter": tensors, "adapter_spec": spec}})  # type: ignore[typeddict-item]
    return path


def read_adapter(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The adapter tensors and spec of an adapter file; a file without them raises naming it."""
    models = codecs.read(path)["models"]
    if "adapter" not in models or "adapter_spec" not in models:
        raise ValueError(f"{path} is not an adapter file; it holds {sorted(models)}")
    return dict(models["adapter"]), dict(models["adapter_spec"])


def key_of(path: Path) -> AdapterKey:
    """``lifecycle.adapter_key`` of the adapter file ``path``; absent or malformed raises naming it."""
    meta = codecs.read(path)["meta"]
    lifecycle = (meta.get("manifest") or {}).get("lifecycle") or {}
    if "adapter_key" not in lifecycle:
        raise ValueError(
            f"{path} carries no manifest.lifecycle.adapter_key; it is not a bank adapter"
        )
    try:
        return AdapterKey.model_validate(json.loads(lifecycle["adapter_key"]))
    except ValueError as exc:
        raise ValueError(f"{path}: malformed adapter_key: {exc}") from None
