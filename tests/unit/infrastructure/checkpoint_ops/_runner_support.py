"""A tiny schema-2 run directory and throwaway operations for the runner tests."""

from pathlib import Path

import torch
from pydantic import BaseModel
from torch import nn

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.types import OperationResult
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from tests.fixtures.manifest_stub import stub_manifest


class Cfg(BaseModel):
    pass


def write_checkpoint(root: Path, *, name: str = "step_00000010.pt") -> Path:
    torch.manual_seed(0)
    gen = nn.Linear(2, 2).state_dict()
    manifest = {**stub_manifest(), "lifecycle": {"stage": "pretrain", "parents": [], "history": []}}
    state = {
        "meta": build_meta(
            role="step", reason="periodic", epoch=1, step=10, fmt="pt",
            topology={"world_size": 1, "parallel_strategy": "none"}, manifest=manifest,
        ),
        "models": {"generator": gen},
        "ema": {"generator": {k: v + 1 for k, v in gen.items()}, "num_updates": 3},
    }  # fmt: skip
    path = root / "run" / "checkpoints" / name
    path.parent.mkdir(parents=True)
    codecs.write(path, state)
    return path


def register(
    name: str, stage: LifecycleStage, mutate, *, witnesses=("operation_declaration_resolves",)
):
    """Register an operation whose ``run`` returns ``mutate(source_state)``."""

    @register_checkpoint_op(name, stage=stage, config=Cfg, report=Cfg, required_witnesses=witnesses)
    class _Op:
        def run(self, ctx):
            ctx_model = ctx.model
            assert ctx_model is None
            return OperationResult(state=mutate(ctx.sources[0]), report=Cfg())

    return _Op


def op_yaml(root: Path, name: str, source: Path, extra: str = "") -> Path:
    path = root / f"{name}.yaml"
    path.write_text(
        f"operation: {name}\nsources: [{source}]\ndevice: cpu\n{extra}", encoding="utf-8"
    )
    return path
