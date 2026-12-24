"""Per-file count of ``torch.fft`` references, the quantity the FFT ratchet bounds."""

from __future__ import annotations

import ast


def count_torch_fft_sites(tree: ast.Module) -> int:
    """References to ``torch.fft`` in code: attribute, ``import torch.fft``, ``from torch[.fft] import``."""
    torch_names = {"torch"}
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "torch" and a.asname:
                    torch_names.add(a.asname)
                elif a.name == "torch.fft" or a.name.startswith("torch.fft."):
                    n += 1
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if (node.module or "").startswith("torch.fft"):
                n += 1
            elif node.module == "torch":
                n += sum(1 for a in node.names if a.name == "fft")
    n += sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr == "fft"
        and isinstance(node.value, ast.Name)
        and node.value.id in torch_names
    )
    return n
