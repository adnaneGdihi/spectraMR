"""Write bank adapters of a tiny two-layer model through the real codec."""

from pathlib import Path

import torch
from torch import nn

from spectramr.config.schemas.adapter_bank import AdapterKey
from spectramr.infrastructure.inference.adapter_kinds import write_adapter
from spectramr.models.lora import inject_lora_adapters

MANIFEST = {
    "run": {
        "config_fingerprint": "0123456789ab",
        "git_sha": "a" * 40,
        "git_dirty": False,
        "seed": 1,
        "run_id": "r1",
        "library_versions": {"torch": "2"},
    },
    "data": {
        "split_hashes": {"train": "h"},
        "split_identity": "file",
        "prior_hash": "declared-none",
        "normalization": {},
        "complex_convention": "unannotated",
    },
}


def tiny_model(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 6))


def write_bank_adapter(path: Path, key: AdapterKey, seed: int) -> Path:
    """An adapter of ``tiny_model(0)`` with random LoRA tensors drawn from ``seed``."""
    model = tiny_model(0)
    inject_lora_adapters(model, target_modules=["0", "2"], rank=2, alpha=4)
    gen = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.data.copy_(torch.randn(p.shape, generator=gen))
    return write_adapter(path, model, key, manifest=MANIFEST)
