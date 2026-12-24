"""The check ``payload.validate`` makes on the ``ops`` part."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def check_ops(ops: Any, manifest: Mapping[str, Any], source: str) -> None:
    """``ops`` holds tensors only, under names the manifest's lifecycle history declares."""
    if not isinstance(ops, Mapping):
        raise ValueError(f"checkpoint {source} needs 'ops' as a mapping keyed by producer name")
    declared = set((manifest.get("lifecycle") or {}).get("history", ()))
    undeclared = sorted(set(ops) - declared)
    if undeclared:
        raise ValueError(
            f"checkpoint {source} has ops key(s) {undeclared} that manifest.lifecycle.history "
            f"does not declare ({sorted(declared)})"
        )

    def leaves(node: Any, where: str) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                leaves(value, f"{where}.{key}")
        elif isinstance(node, list | tuple):
            for i, value in enumerate(node):
                leaves(value, f"{where}[{i}]")
        elif not isinstance(node, torch.Tensor):
            raise ValueError(
                f"checkpoint {source}: {where} is a {type(node).__name__}; ops hold tensors only"
            )

    leaves(ops, "ops")
