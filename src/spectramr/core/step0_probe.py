"""Opt-in observation of the loss terms one training step sums.

The step-0 trace (``infrastructure/training/step0_trace.py``) arms a
:class:`LossTermSink` around the first training iteration, and the gradient-conflict
recorder (``infrastructure/training/gradient_conflict.py``) arms itself on sampled
steps; both can be armed at once. ``BaseLossComputer._stack_components`` reads
:func:`active_loss_sinks` once per call and reports each term to every armed sink;
a strategy that sums its terms by hand reports them through
:func:`report_weighted_terms`. Unarmed, the cost is one ``ContextVar.get``. Lives in ``core`` so the loss computers (``models``) and the
training loop (``infrastructure``) share it without a cross-layer import.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch


@dataclass(frozen=True)
class LossTermObservation:
    """One term as ``_stack_components`` saw it: graph state, applied weight, reach."""

    name: str
    connected: bool
    weight: float
    grad_enabled: bool = True
    #: Why the applied weight is zero (``warmup``, ``declared_zero``, ...); ``None`` if nonzero.
    zero_cause: str | None = None
    #: Built models whose parameters the term's graph reaches; ``None`` = not walked.
    reaches: frozenset[str] | None = None

    @property
    def weight_nonzero(self) -> bool:
        return self.weight != 0.0


@dataclass
class LossTermSink:
    """Collects every term reported while armed, one entry per stacking call.

    ``param_owner`` maps ``id(parameter)`` to the name of the model that owns it;
    when set, each connected term's graph is walked to the parameters it reaches.
    """

    observations: list[LossTermObservation] = field(default_factory=list)
    param_owner: Mapping[int, str] | None = None
    #: Resolved once, at the first term (after the forward): parameters that exist only
    #: then, such as FSDP2's unsharded leaves. Returns ``(owner map, notes)``.
    late_owner: Callable[[], tuple[Mapping[int, str], list[str]]] | None = None
    notes: list[str] = field(default_factory=list)
    error: str | None = None

    def _resolve_late_owner(self) -> None:
        late, self.late_owner = self.late_owner, None
        if late is None or self.param_owner is None:
            return
        extra, notes = late()
        self.param_owner = {**extra, **self.param_owner}
        self.notes.extend(notes)

    def observe_term(
        self,
        name: str,
        value: Any,
        weight: Any,
        *,
        grad_enabled: bool,
        zero_cause: Callable[[], str],
    ) -> None:
        """Record one term. Never raises: a failure is kept in ``error`` for the trace."""
        try:
            if self.late_owner is not None:
                self._resolve_late_owner()
            applied = float(weight)
            connected = is_graph_connected(value)
            reaches = None
            if connected and self.param_owner is not None:
                reaches = reached_models(value, self.param_owner)
            cause = None if applied != 0.0 else zero_cause()
            self.observations.append(
                LossTermObservation(name, connected, applied, grad_enabled, cause, reaches)
            )
        except Exception as exc:  # observe-only: the loss computation must not see it
            if self.error is None:
                self.error = f"{name}: {type(exc).__name__}: {exc}"


class LossTermObserver(Protocol):
    """Anything ``_stack_components`` and :func:`report_weighted_terms` report terms to."""

    def observe_term(
        self,
        name: str,
        value: Any,
        weight: Any,
        *,
        grad_enabled: bool,
        zero_cause: Callable[[], str],
    ) -> None: ...


@runtime_checkable
class ClosureObserver(Protocol):
    """An armed sink that ``StepExecutor`` calls once per closure, before the backward."""

    def after_closure(
        self, *, name: str, model: Any, loss: Any, scaler: Any, global_step: int
    ) -> None: ...


_SINKS: ContextVar[tuple[LossTermObserver, ...]] = ContextVar(
    "spectramr_loss_term_sinks", default=()
)


def active_loss_sinks() -> tuple[LossTermObserver, ...]:
    """Every armed sink, outermost first; empty when nothing observes this step."""
    return _SINKS.get()


@contextmanager
def armed[S: LossTermObserver](sink: S) -> Iterator[S]:
    """Arm ``sink`` beside any already armed; the previous state is restored even on a raise."""
    token = _SINKS.set((*_SINKS.get(), sink))
    try:
        yield sink
    finally:
        _SINKS.reset(token)


def notify_closure_observers(
    *, name: str, model: Any, loss: Any, scaler: Any, global_step: int
) -> None:
    """Hand one closure's loss to every armed :class:`ClosureObserver`; a no-op when unarmed."""
    for sink in _SINKS.get():
        if isinstance(sink, ClosureObserver):
            sink.after_closure(
                name=name, model=model, loss=loss, scaler=scaler, global_step=global_step
            )


def report_weighted_terms(terms: Mapping[str, tuple[Any, Any]]) -> None:
    """Report ``{name: (value, weight)}`` summed by hand, as ``_stack_components`` would.

    For strategies that build ``sum(weight * value)`` themselves. A no-op when unarmed.
    """
    sinks = _SINKS.get()
    if not sinks:
        return
    grad = torch.is_grad_enabled()
    for name, (value, weight) in terms.items():
        for sink in sinks:
            sink.observe_term(
                name, value, weight, grad_enabled=grad, zero_cause=lambda: "caller_supplied"
            )


def reported_sum(terms: Mapping[str, tuple[Any, Any]]) -> Any:
    """Report ``{name: (value, weight)}`` and return ``sum(weight * value)`` in order.

    A term whose weight is exactly 0 is neither reported nor summed: it is not part of
    the objective (an ``alpha = 0`` control's placeholder). ``None`` when none is left.
    """
    live = {n: vw for n, vw in terms.items() if not (isinstance(vw[1], int | float) and vw[1] == 0)}
    report_weighted_terms(live)
    total = None
    for value, weight in live.values():
        total = weight * value if total is None else total + weight * value
    return total


def is_graph_connected(value: Any) -> bool:
    """Whether ``value`` carries autograd history; reads attributes only, never syncs."""
    return (
        bool(getattr(value, "requires_grad", False)) and getattr(value, "grad_fn", None) is not None
    )


def reached_models(value: Any, param_owner: Mapping[int, str]) -> frozenset[str]:
    """Models whose parameters ``value``'s autograd graph accumulates into.

    Walks ``grad_fn.next_functions`` to the ``AccumulateGrad`` leaves and looks up each
    leaf's ``variable``. Graph metadata only: no tensor value is read.
    """
    found: set[str] = set()
    seen: set[Any] = set()  # the nodes themselves: an id() could be reused by a freed node
    stack = [getattr(value, "grad_fn", None)]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        variable = getattr(node, "variable", None)
        if variable is not None and id(variable) in param_owner:
            found.add(param_owner[id(variable)])
        stack.extend(fn for fn, _ in getattr(node, "next_functions", ()))
    return frozenset(found)
