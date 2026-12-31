"""A checkpoint file with one ``generator`` part, for tests of frozen weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from torch import nn

from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from tests.fixtures.manifest_stub import stub_manifest


def write_checkpoint(path: Path, module: nn.Module, part: str = "generator") -> Path:
    meta = build_meta(
        role="step", reason="periodic", epoch=0, step=1, fmt="pt",
        topology={"world_size": 1, "parallel_strategy": "none"}, manifest=cast(Any, stub_manifest()),
    )  # fmt: skip
    codecs.write(path, {"meta": meta, "models": {part: module.state_dict()}})
    return path
