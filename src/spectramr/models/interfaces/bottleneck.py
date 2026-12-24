"""Models that declare which submodule is their bottleneck, for embedding capture.

The bottleneck is located by this declaration, never by a module-name heuristic: a
model that does not declare one cannot have its embeddings captured, and a run that
asks for them refuses to start. Two signals locate a sample's row among the calls: the
chunked callers announce where each chunk ends (its last bottleneck call is that
chunk's final reverse step), and a model that folds samples into the batch axis
declares the fold around the backbone call. With no listener both are no-ops.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, Protocol, runtime_checkable

import torch.nn as nn

__all__ = [
    "BottleneckLayout",
    "BottleneckNotDeclaredError",
    "ChunkListener",
    "ExposesBottleneck",
    "batch_fold",
    "chunk_finished",
    "chunks_started",
    "current_batch_fold",
    "delegated_bottleneck",
    "held_out_scoring",
    "in_held_out_scoring",
    "in_scored_call",
    "listening_to_chunks",
    "partial_view_reason",
    "partial_views",
    "scored_reconstruction",
]

#: How the bottleneck output stores its features, which decides how they are pooled.
#: ``interleaved_complex`` is a real tensor ``[B, 2C, ...]`` ordered ``[r0, i0, r1, i1, ...]``.
BottleneckLayout = Literal["real", "interleaved_complex", "complex"]


class BottleneckNotDeclaredError(TypeError):
    """The model (or the backbone it delegates to) does not implement ``ExposesBottleneck``."""


@runtime_checkable
class ExposesBottleneck(Protocol):
    """A model whose bottleneck output is a ``[B, C, ...]`` feature map."""

    def bottleneck_module(self) -> nn.Module:
        """The submodule whose forward output is the bottleneck feature map."""
        ...

    def bottleneck_layout(self) -> BottleneckLayout:
        """How that output stores its features."""
        ...


class ChunkListener(Protocol):
    """Told where each chunk of a chunked validation call ends.

    The two chunkers emit it: ``sample_reverse_path`` (a chunk's last bottleneck call is
    its final reverse step) and ``forward_in_chunks`` (one forward per chunk).
    """

    def chunks_started(self) -> None: ...

    def chunk_finished(self, rows: int) -> None: ...

    def scored_entered(self, rung: float | None, mask: Any, held_out: bool) -> bool: ...


_LISTENER: ContextVar[ChunkListener | None] = ContextVar("chunk_listener", default=None)
_BATCH_FOLD: ContextVar[int] = ContextVar("bottleneck_batch_fold", default=1)
_SCORED: ContextVar[bool] = ContextVar("scored_reconstruction", default=False)
_PARTIAL: ContextVar[str | None] = ContextVar("partial_views", default=None)
_HELD_OUT: ContextVar[bool] = ContextVar("held_out_scoring", default=False)


@contextmanager
def listening_to_chunks(listener: ChunkListener) -> Iterator[None]:
    """Route the chunkers' signals to ``listener`` for the block."""
    token = _LISTENER.set(listener)
    try:
        yield
    finally:
        _LISTENER.reset(token)


def chunks_started() -> None:
    """Called by a chunker before its first chunk; replaces any earlier chunked call."""
    listener = _LISTENER.get()
    if listener is not None:
        listener.chunks_started()


def chunk_finished(rows: int) -> None:
    """Called by a chunker after each chunk of ``rows`` samples."""
    listener = _LISTENER.get()
    if listener is not None:
        listener.chunk_finished(int(rows))


@contextmanager
def batch_fold(factor: int) -> Iterator[None]:
    """Declare that the wrapped backbone call carries ``factor`` rows per sample, sample-major.

    Composes with an enclosing fold: the rows per sample multiply.
    """
    token = _BATCH_FOLD.set(_BATCH_FOLD.get() * int(factor))
    try:
        yield
    finally:
        _BATCH_FOLD.reset(token)


def current_batch_fold() -> int:
    """Rows per sample of the backbone call in flight (1 when nothing is folded)."""
    return _BATCH_FOLD.get()


@contextmanager
def scored_reconstruction(rung: float | None = None, mask: Any = None) -> Iterator[None]:
    """Mark the block computing the reconstruction validation scores.

    A capture prefers the bottleneck calls made here: a validation step may call the
    network again afterwards (residual members, a second repetition), and those must
    not overwrite its embedding. A cascading validation scores one block per rung and
    names it (``rung``: its acceleration; ``mask``: the mask that produced its input);
    the listener keeps only the rung it pinned, so the others run unmarked.
    """
    listener = _LISTENER.get()
    if listener is None:
        keep = True
    else:
        keep = listener.scored_entered(None if rung is None else float(rung), mask, _HELD_OUT.get())
    token = _SCORED.set(bool(keep))
    try:
        yield
    finally:
        _SCORED.reset(token)


def in_scored_call() -> bool:
    """Whether the call in flight runs inside ``scored_reconstruction``."""
    return _SCORED.get()


def in_held_out_scoring() -> bool:
    """Whether the call in flight belongs to a held-out severity point."""
    return _HELD_OUT.get()


@contextmanager
def held_out_scoring() -> Iterator[None]:
    """Mark a held-out (out-of-distribution) severity point; its scored blocks never pin."""
    token = _HELD_OUT.set(True)
    try:
        yield
    finally:
        _HELD_OUT.reset(token)


@contextmanager
def partial_views(reason: str) -> Iterator[None]:
    """Declare that calls in the block see only part of each sample (windows, tiles).

    No bottleneck row there describes a whole sample, so a capture refuses them.
    """
    token = _PARTIAL.set(reason)
    try:
        yield
    finally:
        _PARTIAL.reset(token)


def partial_view_reason() -> str | None:
    """Why the call in flight sees part of each sample; None for a whole-sample call."""
    return _PARTIAL.get()


def delegated_bottleneck(owner: object, backbone: object) -> ExposesBottleneck:
    """``backbone`` when it declares a bottleneck; raises naming both classes otherwise."""
    if not isinstance(backbone, ExposesBottleneck):
        raise BottleneckNotDeclaredError(
            f"{type(owner).__name__} delegates its bottleneck to its backbone "
            f"{type(backbone).__name__}, which does not implement ExposesBottleneck; "
            "logging.diagnostics.embeddings cannot capture this model."
        )
    return backbone
