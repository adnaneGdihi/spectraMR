"""Count the tensor-to-host scalar reads (``.item()``, ``int(t)``, ``bool(t)``) of a call."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _Counter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        self.reads += func is torch.ops.aten._local_scalar_dense.default
        return func(*args, **(kwargs or {}))


def host_reads(call: Callable[[], Any]) -> int:
    """The number of scalar reads ``call`` makes; each one blocks on a CUDA tensor."""
    with _Counter() as counter:
        call()
    return counter.reads
