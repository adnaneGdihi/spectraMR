"""Keep the network-backed metrics built for the whole run.

``ValidationMetricsComputer.reset`` drops every metric instance before a validation pass, so
no accumulated state crosses it. Most metrics cost microseconds to build again. A perceptual
backbone draws ~140 M initial weights and then reads the trained ones over them, once per pass.
:class:`InstanceReuse` returns the first instance of those instead, with its accumulated state
cleared, and rebuilds everything it does not list.

The initial weights come from the global CPU generator, so a pass that skips the construction
would leave every later CPU draw of the pass on other values, and a resumed run (which builds
again) would not match an uninterrupted one. The draws are therefore counted at construction and
consumed again on reuse. A constructor that draws in any other way is never reused.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from spectramr.core.metrics.registry import MetricsRegistry

__all__ = ["NETWORK_METRICS", "InstanceReuse", "advance_cpu_stream"]

#: Metrics whose constructor loads a network and whose value depends on the call alone.
NETWORK_METRICS: frozenset[str] = frozenset({"dists", "lpips", "lpips_alex"})

_CHUNK = 1 << 14


class _UniformDraws(TorchDispatchMode):
    """Count the 32-bit words float32 ``uniform_`` takes from the global CPU generator."""

    def __init__(self) -> None:
        super().__init__()
        self.words = 0
        self.only_uniform = True

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        if torch.Tag.nondeterministic_seeded in func.tags:
            if (
                func is torch.ops.aten.uniform_.default
                and args[0].dtype is torch.float32
                and args[0].device.type == "cpu"
                and kwargs.get("generator") is None
            ):
                self.words += args[0].numel()
            else:
                self.only_uniform = False
        return func(*args, **kwargs)


def advance_cpu_stream(words: int) -> None:
    """Move the global CPU generator past ``words`` 32-bit draws."""
    # An int64 draw takes two words, which is faster than two float32 draws.
    pairs = torch.empty(_CHUNK, dtype=torch.int64, device="cpu")
    full, rest = divmod(words, 2 * _CHUNK)
    for _ in range(full):
        pairs.random_()
    pairs[: rest // 2].random_()
    torch.empty(rest % 2, dtype=torch.float32, device="cpu").uniform_()


def _clear_state(instance: Any) -> None:
    """Reset the torchmetrics states inside ``instance`` (LPIPS keeps every score it returned)."""
    if isinstance(instance, torch.nn.Module):
        for module in instance.modules():
            reset = getattr(module, "reset", None)
            if callable(reset):
                reset()


class InstanceReuse:
    """Builds metric instances, handing back the network-backed ones already built."""

    def __init__(self) -> None:
        self._built: dict[tuple[str, str], tuple[Any, int]] = {}

    def build(self, name: str, device: Any) -> Any:
        """An instance of ``name`` on ``device`` with no accumulated state."""
        if name not in NETWORK_METRICS:
            return MetricsRegistry.get(name, device=device)
        key = (name, str(device))
        if key in self._built:
            instance, words = self._built[key]
            advance_cpu_stream(words)
            return instance
        with _UniformDraws() as draws:
            instance = MetricsRegistry.get(name, device=device)
        if draws.only_uniform:
            self._built[key] = (instance, draws.words)
        return instance

    def clear_state(self) -> None:
        """Drop what the kept instances accumulated over the pass."""
        for instance, _ in self._built.values():
            _clear_state(instance)
