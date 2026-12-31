"""The stages of a multi-stage strategy as replicas on several data-parallel ranks.

A stage is called by its own methods and stepped by its own optimizer or by ``opt_g``, some of them
inside the loss, so no wrapper's forward could reduce it. The strategy averages the gradients
itself: after each stage backward, and at the end of the backward of the total loss.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn

from spectramr.core.parallel_groups import dp_group, dp_world_size
from spectramr.infrastructure.distributed.gradient_average import average_gradients
from spectramr.infrastructure.distributed.owned_modules import sync_frozen_module
from spectramr.infrastructure.distributed.pass_gather import gather_over_data_ranks
from spectramr.infrastructure.distributed.running_statistics import broadcast_buffers

__all__ = ["StageReplicas"]


class StageReplicas:
    """Keeps the stages of every data rank equal; does nothing in a single process."""

    def __init__(self, parallel: Any) -> None:
        # Without a parallel block nothing is asked of the process group.
        self.active = parallel is not None and dp_world_size() > 1
        self._sync_batch_norm = bool(getattr(parallel, "sync_batch_norm", False))
        self._agreed: set[str] = set()

    def adopt(self, model: nn.Module) -> nn.Module:
        """``model`` with rank 0's weights; call it before an optimizer holds its parameters."""
        if not self.active:
            return model
        if self._sync_batch_norm:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model, dp_group())
        sync_frozen_module(model)
        return model

    def trainable_changed(self) -> None:
        """Other parameters train from here on, on every rank."""
        self._agreed.clear()

    def average(self, name: str, params: Iterable[nn.Parameter]) -> None:
        """Average the gradients of ``params``, which optimizer ``name`` steps next.

        Raises:
            RuntimeError: The ranks hold gradients for different parameters.
        """
        if not self.active:
            return
        params = list(params)
        if name not in self._agreed:
            held = gather_over_data_ranks([p.grad is not None for p in params])
            if any(other != held[0] for other in held):
                raise RuntimeError(
                    f"[Multi] {name}: the ranks trained different parameters in this step, so their "
                    "gradients cannot be averaged. A routine must call the same stages on every rank."
                )
            self._agreed.add(name)
        average_gradients(params, dp_group())

    def average_after_backward(
        self, loss: torch.Tensor, name: str, params_of: Callable[[], list[nn.Parameter]]
    ) -> None:
        """Average ``params_of()`` when the backward through ``loss`` ends, before a scaler or a clip
        reads them; DDP's reducer finishes in the same callback queue."""
        if not self.active or not loss.requires_grad:
            return
        params = params_of()

        def at_the_end(_: torch.Tensor) -> None:
            torch.autograd.Variable._execution_engine.queue_callback(
                lambda: self.average(name, params)
            )

        loss.register_hook(at_the_end)

    def sync_buffers(self, models: Iterable[nn.Module]) -> None:
        """Rank 0's running statistics on every rank, as DDP keeps them; those of a stage wholly in
        eval mode do not move."""
        if self.active:
            broadcast_buffers(m for m in models if any(part.training for part in m.modules()))
