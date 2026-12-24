"""One validation pass of the bottleneck-embedding capture (see ``bottleneck_embeddings``)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from spectramr.infrastructure.training.embedding_pooling import (
    RowTrack,
    acquired_fraction,
    pool_features,
)
from spectramr.infrastructure.training.embedding_store import POOLING, write_pass
from spectramr.infrastructure.training.validation_rows import IDENTIFIER_KEYS, batch_identifiers
from spectramr.models.interfaces.bottleneck import (
    current_batch_fold,
    in_scored_call,
    listening_to_chunks,
    partial_view_reason,
)

__all__ = ["EmbeddingPass"]


class EmbeddingPass:
    """One validation (or test) pass: pooled rows on the device until ``finish``."""

    def __init__(self, owner: Any, module: torch.nn.Module, split: str, it: int):
        self.owner, self.module, self.split, self.iteration = owner, module, split, it
        self._feats: list[torch.Tensor] = []
        self._fracs: list[torch.Tensor] = []
        self._calls: list[int] = []
        self._ids: list[dict[str, Any]] = []
        self._rows = 0
        self.rung_used = False
        self._reset_batch()

    def _reset_batch(self) -> None:
        self._n_calls = 0
        self._error: str | None = None
        # Every call, and the calls made inside ``scored_reconstruction`` (preferred).
        self._all, self._scored = RowTrack(), RowTrack()
        self._scored_mask: Any = None
        self._rung_seen = self._pin_taken = False

    def _tracks(self) -> tuple[RowTrack, ...]:
        return (self._all, self._scored) if in_scored_call() else (self._all,)

    @property
    def full(self) -> bool:
        return self._rows >= self.owner.cfg.max_samples

    @property
    def _off(self) -> bool:
        return self.full or self.owner.disabled_reason is not None

    def _hook(self, _module: Any, _inputs: Any, output: Any) -> None:
        self._n_calls += 1
        if self._error is not None:
            return
        out = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(out, torch.Tensor):
            self._error = f"the bottleneck returned {type(out).__name__}, not a tensor"
            return
        partial = partial_view_reason()
        if partial is not None:
            self._error = f"a bottleneck call saw part of each sample ({partial})"
            return
        fold = current_batch_fold()
        try:
            pooled = pool_features(out, self.owner.layout)
        except ValueError as exc:
            self._error = f"pooling failed: {exc}"
            return
        if fold > 1:
            if pooled.shape[0] % fold:
                self._error = (
                    f"a call of {pooled.shape[0]} rows is not a multiple of its fold {fold}"
                )
                return
            pooled = pooled.reshape(-1, fold, pooled.shape[1]).mean(dim=1)
        for track in self._tracks():
            track.call(pooled)

    def chunks_started(self) -> None:
        """``ChunkListener``: a chunked call begins; it replaces any earlier one."""
        for track in self._tracks():
            track.started()

    def chunk_finished(self, rows: int) -> None:
        """``ChunkListener``: the latest call was this chunk's last (its final reverse step)."""
        for track in self._tracks():
            track.finished(rows)

    def scored_entered(self, rung: float | None, mask: Any, held_out: bool) -> bool:
        """``ChunkListener``: a scored block starts; True when its calls are the row's."""
        if held_out:
            return False
        if rung is None:
            self._scored.entered = True
            return True
        self._rung_seen = True
        pinned = self.owner.pinned_rung
        if self._pin_taken or pinned is None or float(rung) != pinned:
            return False
        # The first block at the pinned rung wins; the mask it scored at gives R.
        self._pin_taken = True
        self._scored = RowTrack()
        self._scored.entered = True
        self._scored_mask = mask
        return True

    @contextmanager
    def window(self) -> Iterator[None]:
        """Hook the bottleneck and listen to the chunkers for the in-distribution step."""
        self._reset_batch()
        if self._off:
            yield
            return
        handle = self.module.register_forward_hook(self._hook)
        try:
            with listening_to_chunks(self):
                yield
        finally:
            handle.remove()

    def _batch_error(self, track: RowTrack) -> str | None:
        if self._rung_seen and not self._pin_taken:
            return f"the pinned cascade rung R={self.owner.pinned_rung} was not scored"
        return self._error or track.error

    def add(self, batch: Any, batch_n: int) -> None:
        """Record the batch the last ``window`` saw; disables the run when rows are ambiguous."""
        track = self._scored if self._scored.seen else self._all
        calls, error, feats = self._n_calls, self._batch_error(track), track.rows()
        mask_source = batch if self._scored_mask is None else {"mask": self._scored_mask}
        self.rung_used = self.rung_used or self._pin_taken
        self._reset_batch()
        if self._off:
            return
        where = f"({self.split}, iteration {self.iteration})"
        if error is not None:
            self.owner.disable(f"{error} {where}")
            return
        if feats is None:
            self.owner.disable(
                f"the bottleneck {self.owner.module_path!r} was not called by validation_step "
                + where
            )
            return
        if feats.shape[0] != batch_n:
            self.owner.disable(
                f"{feats.shape[0]} bottleneck rows for a validation batch of {batch_n} samples "
                "(an undeclared batch fold); rows would misalign"
            )
            return
        keep = min(batch_n, self.owner.cfg.max_samples - self._rows)
        try:
            frac = acquired_fraction(mask_source, batch_n, feats.device)
            ids = batch_identifiers(batch, batch_n)
        except (ValueError, RuntimeError, TypeError) as exc:
            # A capture defect must not fail the validation batch it rode on.
            self.owner.disable(f"reading the batch failed: {type(exc).__name__}: {exc}")
            return
        self._feats.append(feats[:keep])
        self._fracs.append(frac[:keep])
        self._calls.append(calls)
        self._ids.append({"n": keep, **ids})
        self._rows += keep

    def finish(self, tb_writer: Any = None) -> Path | None:
        """Write the pass (one host transfer per column) and return the npz path."""
        if not self._feats or self.owner.disabled_reason is not None:
            return None
        owner = self.owner
        path = owner.out_dir / f"{self.split}_iter{self.iteration:08d}.npz"
        rung = owner.pinned_rung if self.rung_used else float("nan")
        try:
            features, r, ids = write_pass(
                path,
                feats=self._feats,
                fracs=self._fracs,
                calls=self._calls,
                ids=self._ids,
                scalars={
                    "module_path": owner.module_path,
                    "pooling": POOLING[owner.layout],
                    "arm": owner.arm,
                    "split": self.split,
                    "iteration": self.iteration,
                    "rung": rung,
                    "rung_rule": owner.rung_rule if self.rung_used else "no cascade",
                },
            )
            owner.record_written(path.name)
            if tb_writer:
                header = [*IDENTIFIER_KEYS, "R"]
                meta = [
                    [*(ids[k][i] for k in IDENTIFIER_KEYS), f"{r[i]:.3g}"] for i in range(len(r))
                ]
                tb_writer.embedding(
                    torch.from_numpy(features),
                    meta,
                    header,
                    "embeddings/bottleneck",
                    self.iteration,
                )
        except OSError as exc:
            owner.disable(f"writing the {self.split} pass failed: {exc}")
            return None
        return path
