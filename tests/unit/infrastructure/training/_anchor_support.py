"""A tiny parent checkpoint, optionally carrying a ``fisher_diagonal`` operation, for the anchor tests."""

from pathlib import Path

import torch
from torch import nn

from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from tests.fixtures.manifest_stub import stub_manifest


def write_parent(root: Path, model: nn.Module, *, fisher: float | None = None) -> Path:
    """Write ``model`` as the parent's generator; ``fisher`` fills ``ops["fisher_diagonal"]["diag"]``."""
    history = [] if fisher is None else ["fisher_diagonal"]
    manifest = {
        **stub_manifest(),
        "lifecycle": {"stage": "pretrain", "parents": [], "history": history},
    }
    state = {
        "meta": build_meta(
            role="step", reason="periodic", epoch=1, step=10, fmt="pt",
            topology={"world_size": 1, "parallel_strategy": "none"}, manifest=manifest,
        ),
        "models": {"generator": model.state_dict()},
    }  # fmt: skip
    if fisher is not None:
        diag = {n: torch.full_like(p, fisher) for n, p in model.named_parameters()}
        state["ops"] = {"fisher_diagonal": {"diag": diag, "num_samples": torch.tensor(4)}}
    path = root / "run" / "checkpoints" / "step_00000010.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    codecs.write(path, state)
    return path
