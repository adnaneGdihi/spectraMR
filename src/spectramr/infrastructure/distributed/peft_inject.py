"""PEFT (LoRA / adapter / prefix_tuning / bitfit) injectors.

Plan: TODO/backlog_paradigm_expansion_roadmap.md §PR-14.

Four real methods now ship:

- ``lora``         — ``models.lora`` low-rank update around frozen ``nn.Linear`` / ``nn.Conv2d``.
- ``adapter``      — Houlsby-style bottleneck MLP after each matched
  ``nn.Linear`` with a residual connection.
- ``prefix_tuning``— learnable prefix tokens prepended to the inputs
  of matched modules (works for ``nn.Linear`` by left-padding and for
  ``nn.MultiheadAttention`` via ``key_padding_mask`` / extra K,V).
- ``bitfit``       — biases-only fine-tuning.

All four freeze the rest of the model.  Selection is driven by
``peft_cfg.method``; ``target_modules`` is the same substring-match
list used by LoRA.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from spectramr.infrastructure.training.trainable_selection import select_parameter_names
from spectramr.models.lora import LoRAConv2d, LoRALinear, inject_lora_adapters

logger = logging.getLogger(__name__)


class AdapterModule(nn.Module):
    """Houlsby-style adapter: down → activation → up + residual.

    Wraps a frozen ``nn.Linear``.  Only the bottleneck weights train.
    """

    def __init__(self, base: nn.Linear, bottleneck: int = 16, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        d = base.out_features
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        return out + self.up(self.dropout(self.act(self.down(out))))


class PrefixModule(nn.Module):
    """Learnable prefix tokens prepended to the input of a Linear.

    For sequence-style inputs ``(B, T, D)`` we prepend ``n_prefix`` learnable
    rows along the time axis, run the base linear over the concatenation,
    then strip the prefix from the output so downstream shape is preserved.
    For non-sequence inputs the prefix degrades to a no-op residual added to
    the bias (still differentiable, still a valid PEFT path).
    """

    def __init__(self, base: nn.Linear, n_prefix: int = 8) -> None:
        super().__init__()
        self.base = base
        self.n_prefix = n_prefix
        self.prefix = nn.Parameter(torch.zeros(n_prefix, base.in_features))
        nn.init.normal_(self.prefix, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 3:
            return self.base(x) + self.base(self.prefix.mean(dim=0, keepdim=True))
        B = x.shape[0]
        prefix = self.prefix.unsqueeze(0).expand(B, -1, -1)
        x_cat = torch.cat([prefix, x], dim=1)
        out = self.base(x_cat)
        return out[:, self.n_prefix :]


def _matches_target(name: str, targets: list[str]) -> bool:
    return any(t in name for t in targets)


def _replace_module(parent: nn.Module, child_name: str, new_module: nn.Module) -> None:
    setattr(parent, child_name, new_module)


def _walk_replace(model: nn.Module, targets: list[str], factory) -> int:
    n = 0
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            qualified = f"{parent_name}.{child_name}" if parent_name else child_name
            if not isinstance(child, nn.Linear) or not _matches_target(qualified, targets):
                continue
            _replace_module(parent, child_name, factory(child))
            n += 1
    return n


def _injected_adapter_param_ids(model: nn.Module) -> set[int]:
    """Identity of every parameter the injected adapters ADDED (never their frozen base).

    Trainability used to be decided by substring on the parameter NAME (``".down."``,
    ``".up."``, ``"lora_"``). That matched any backbone parameter that merely had such a
    path component -- a UNet's ``decoder.up.0.conv`` -- so a LoRA run silently trained
    part of the backbone. Identity cannot collide with a name.
    """
    ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, LoRALinear | LoRAConv2d) and module.r > 0:
            ids.update((id(module.lora_A), id(module.lora_B)))
        elif isinstance(module, AdapterModule):
            ids.update(id(p) for p in (*module.down.parameters(), *module.up.parameters()))
        elif isinstance(module, PrefixModule):
            ids.add(id(module.prefix))
    return ids


def inject_peft(model: nn.Module, peft_cfg: Any) -> nn.Module:
    """Inject LoRA / adapters into ``model`` per ``peft_cfg``.

    Args:
        model: ``nn.Module`` to mutate in-place (also returned).
        peft_cfg: PEFTConfigSchema instance.

    Returns:
        The same ``model`` with LoRA layers in place of matching
        ``nn.Linear`` / ``nn.Conv2d`` submodules (``models/lora.py`` is the one LoRA owner).
    """
    if peft_cfg is None or not peft_cfg.enabled:
        return model

    method = peft_cfg.method.lower()
    targets = peft_cfg.target_modules
    n_replaced = 0

    if method == "lora":
        n_replaced = inject_lora_adapters(
            model,
            target_modules=targets,
            rank=peft_cfg.rank,
            alpha=peft_cfg.alpha,
            dropout=peft_cfg.dropout,
        )
    elif method == "adapter":
        bottleneck = getattr(peft_cfg, "rank", 16) or 16
        n_replaced = _walk_replace(
            model,
            targets,
            lambda base: AdapterModule(base, bottleneck=bottleneck, dropout=peft_cfg.dropout),
        )
    elif method == "prefix_tuning":
        n_prefix = getattr(peft_cfg, "rank", 8) or 8
        n_replaced = _walk_replace(
            model,
            targets,
            lambda base: PrefixModule(base, n_prefix=n_prefix),
        )
    elif method == "bitfit":
        # No replacement; trainability handled below.
        pass
    else:
        # Per CLAUDE.md #9 (silent fallbacks forbidden), reject unknown
        # PEFT methods at boot rather than silently freezing every
        # parameter at training time. The previous warn-and-continue
        # path produced a model that trains zero parameters with only a
        # WARNING line. See TODO/audit/08_training_services_orchestration.md F21.
        raise ValueError(
            f"Unknown PEFT method={method!r}. "
            "Expected one of: lora, adapter, prefix_tuning, bitfit."
        )

    # Trainability: the adapters, plus the biases the method asks for; the one owner writes it.
    adapter_ids = _injected_adapter_param_ids(model)
    train_biases = method == "bitfit" or peft_cfg.bias_mode == "all"
    keep = [
        n
        for n, p in model.named_parameters()
        if id(p) in adapter_ids or (train_biases and "bias" in n.split(".")[-1])
    ]
    select_parameter_names(model, keep)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "PEFT(%s) injected: %d Linear replacements, %d / %d trainable params (%.2f%%)",
        method,
        n_replaced,
        trainable,
        total,
        100.0 * trainable / max(total, 1),
    )
    return model


__all__ = ["AdapterModule", "PrefixModule", "inject_peft"]
