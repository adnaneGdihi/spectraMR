"""Declarations of the checkpoint-operation contract (SPEC-LIFECYCLE-001 X3, rulings 6b and 6d.1).

The runner owns IO, device, loaders and the one model instance; an operation never touches a file.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel
from torch import Tensor, nn

from spectramr.infrastructure.checkpointing.payload import RunState


@dataclass(frozen=True)
class OperationContext:
    """Everything an operation may read; ``load_weights(source_index, part)`` swaps into ``model``."""

    sources: Sequence[RunState]
    config: BaseModel
    loaders: Mapping[str, Any]
    device: str
    model: nn.Module | None  # None unless the operation declared needs_model
    load_weights: Callable[[int, str], None]
    source_paths: Sequence[Path] = ()
    read_state: Callable[[Path], RunState] | None = None  # runner-owned reader for files beside the sources
    settings: Any = None  # the run's frozen settings; None when the operation reads no loader or model
    source_paths: Sequence[Path] = ()  # the resolved file of each source, in order
    forward: Callable[[Tensor], Tensor] | None = None  # the source arm's inference strategy forward_tensor, on ``model``; set with it


@dataclass(frozen=True)
class OperationResult:
    state: RunState
    report: BaseModel


class CheckpointOperation(Protocol):
    name: ClassVar[str]

    def run(self, ctx: OperationContext) -> OperationResult: ...
