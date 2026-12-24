"""Runs the line saliency on test slices through a strategy's own validation forward.

The held-out test pass attaches a recorder to the strategy; the strategy's
``validation_step`` hands it each batch with the context its scored forward ran on, so the
perturbed copies go through the same input preparation, the same forward and the same
metric transform (``_metric_transform_views``) as the reported score. The error is the
registered ``nrmse`` per sample. Coil maps and every other context tensor are the
unperturbed batch's, broadcast over the copies; only the measurement, the model input and
the mask change.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import torch

from spectramr.data.batch_types import TrainingBatch, read_batch_field
from spectramr.infrastructure.training.kspace_line_saliency_admission import (
    batch_refusal as _refusal,
)
from spectramr.infrastructure.training.kspace_line_saliency_probe import probe_slice
from spectramr.infrastructure.training.strategies.validation_chunking import (
    reconstruction_output,
    slice_batch_aligned,
)
from spectramr.infrastructure.training.utils.training_utils import (
    clamp_to_range,
    output_range_enforced,
)
from spectramr.infrastructure.training.validation_rows import identifier_strings

__all__ = [
    "FULL_KSPACE_KEY",
    "ID_COLUMNS",
    "KSpaceLineSaliencyRecorder",
    "attached_recorder",
    "batch_view",
    "id_cell",
]

#: The fully sampled k-space in the loader's normalisation frame (the coil-map estimator's key).
FULL_KSPACE_KEY = "kspace"
#: Loader identifiers copied onto each row, in ``test_pass.case_id`` order.
ID_COLUMNS: tuple[str, ...] = ("subject_id", "contrast", "file_id", "slice_index")
#: The strategy attribute the test pass binds a recorder to.
_ATTR = "_test_line_saliency"


def attached_recorder(strategy: Any) -> KSpaceLineSaliencyRecorder | None:
    """The recorder the test pass bound to ``strategy``, if any."""
    return getattr(strategy, _ATTR, None)


def _tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, dict):
        value = value.get("data")
    return value if isinstance(value, torch.Tensor) else None


def _take(value: torch.Tensor | None, b: int, n: int) -> torch.Tensor | None:
    if value is None:
        return None
    return value[b : b + 1] if value.shape[0] == n else value


def id_cell(joined: str, b: int) -> str:
    parts = joined.split("|")
    return parts[b] if len(parts) > b else joined


def _expand(value: Any, k: int) -> Any:
    """Broadcast every leading-1 tensor to ``k`` copies; ``expand`` shares the storage."""
    if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == 1:
        return value.expand(k, *value.shape[1:])
    if isinstance(value, dict):
        return {key: _expand(v, k) for key, v in value.items()}
    return value


def batch_view(batch: Any, b: int, n: int, k: int) -> Any:
    """Sample ``b`` of a dict or ``TrainingBatch``, broadcast to ``k`` copies."""
    if isinstance(batch, TrainingBatch):
        names = [f.name for f in dataclasses.fields(batch) if f.name not in ("axes", "metadata")]
        own = slice_batch_aligned({name: getattr(batch, name) for name in names}, b, b + 1, n)
        meta = _expand(slice_batch_aligned(dict(batch.metadata), b, b + 1, n), k)
        own = {key: _expand(v, k) for key, v in own.items()}
        return dataclasses.replace(batch, **own, metadata=meta)
    if isinstance(batch, Mapping):  # a collated dict; TrainingBatch is handled above
        return _expand(slice_batch_aligned(dict(batch), b, b + 1, n), k)
    return batch


@dataclasses.dataclass(frozen=True)
class _Slice:
    """One test slice: input, target and context sliced to it; mask and ``kspace`` if present."""

    y: torch.Tensor
    target: torch.Tensor
    ctx: dict[str, Any]
    mask: torch.Tensor | None
    full: torch.Tensor | None
    batch_data: Any
    index: int
    batch: int


class KSpaceLineSaliencyRecorder:
    """Collects one row per probed line for the first ``max_slices`` test slices."""

    def __init__(
        self,
        *,
        pe_dim: int,
        max_slices: int,
        line_stride: int,
        chunk: int,
        prepare_full: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if pe_dim not in (-1, -2):
            raise ValueError(f"phase_encode_axis must be -1 or -2, got {pe_dim}.")
        self.pe_dim, self.max_slices = pe_dim, max_slices
        self.line_stride, self.chunk = line_stride, chunk
        self.prepare_full = prepare_full
        self.rows: list[dict[str, Any]] = []
        self.slices: list[dict[str, Any]] = []
        self.forwards = 0
        # The applied settings (forward kind, caps, rung), stamped into test_metrics.json.
        self.applied: dict[str, Any] = {}
        # Probe copies the reconstruction refused, with why (written to test_metrics.json).
        self.notes: list[str] = []
        # The first batch refusal stops probing; the test pass raises it after its own outputs.
        self.refusal: str | None = None
        self._checked = False

    def bind(self, strategy: Any) -> None:
        setattr(strategy, _ATTR, self)

    @staticmethod
    def unbind(strategy: Any) -> None:
        setattr(strategy, _ATTR, None)

    @property
    def done(self) -> bool:
        return self.refusal is not None or len(self.slices) >= self.max_slices

    def guarded(self, probe: Callable[..., None], *args: Any) -> None:
        """Run ``probe``; whatever it raises (an OOM too) becomes the run's refusal.

        Called inside ``validation_step``: an exception there would end the test pass before
        a score is written. The test pass raises the refusal after its outputs are on disk.
        """
        if self.done:
            return
        try:
            probe(*args)
        # Every failure of the opt-in probe is recorded, an OOM included.
        except Exception as exc:
            first = str(exc).splitlines()[0] if str(exc) else ""
            self.refusal = (
                "logging.diagnostics.kspace_line_saliency: the probe raised "
                f"{type(exc).__name__}: {first}"
            )
            self.notes.append(self.refusal)

    def observe(
        self,
        strategy: Any,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_context: dict[str, Any] | None,
        batch_data: Any,
    ) -> None:
        """Probe the lines of each slice of this batch until ``max_slices`` are done."""
        self.guarded(self._observe, strategy, input_batch, target_batch, batch_context, batch_data)

    def _observe(
        self,
        strategy: Any,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_context: dict[str, Any] | None,
        batch_data: Any,
    ) -> None:
        n = int(input_batch.shape[0])
        ids = identifier_strings(batch_data, n)
        context = batch_context or {"use_dc": False, "measured_kspace": None}
        full_all = _tensor(read_batch_field(batch_data, FULL_KSPACE_KEY))
        mask_all = _tensor(context.get("mask"))
        if mask_all is None:
            mask_all = _tensor(read_batch_field(batch_data, "mask"))
        with torch.no_grad():
            for b in range(n):
                if self.done:
                    return
                s = _Slice(
                    y=input_batch[b : b + 1],
                    target=target_batch[b : b + 1],
                    ctx=slice_batch_aligned(context, b, b + 1, n),
                    mask=_take(mask_all, b, n),
                    full=_take(full_all, b, n),
                    batch_data=batch_data,
                    index=b,
                    batch=n,
                )
                self._slice(strategy, s, {k: id_cell(ids.get(k, ""), b) for k in ID_COLUMNS})

    def _slice(self, strategy: Any, s: _Slice, cells: dict[str, str]) -> None:
        full = None if s.full is None else s.full.to(s.y.device)
        if full is not None and self.prepare_full is not None:
            full = self.prepare_full(full)
        mask = None if s.mask is None else s.mask.to(s.y.device)
        if mask is not None and not (mask.is_floating_point() or mask.is_complex()):
            mask = mask.to(torch.float32)
        measured = _tensor(s.ctx.get("measured_kspace"))
        self.refusal = _refusal(
            mask is not None,
            full is not None,
            full is not None
            and mask is not None
            and full.shape == s.y.shape
            and (measured is None or measured.shape == s.y.shape)
            and mask.ndim == s.y.ndim
            and mask.shape[self.pe_dim] == s.y.shape[self.pe_dim],
        )
        if self.refusal is not None:
            return

        def forward(copies: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
            return self._score(strategy, copies, masks, s)

        if not self._checked:
            # Once per run: a second forward of the first slice must reproduce the first.
            # allclose, not equal: GPU kernels may reorder sums; dropout or a draw does not.
            same = torch.allclose(forward(s.y, mask), forward(s.y, mask), rtol=1e-4, atol=1e-7)
            self.forwards += 2
            self._checked = True
            self.refusal = _refusal(deterministic=same)
            if self.refusal is not None:
                return
        probe = probe_slice(
            forward,
            measurement=s.y,
            reference=full,
            mask=mask,
            pe_dim=self.pe_dim,
            stride=self.line_stride,
            chunk=self.chunk,
            cells=cells,
            index=len(self.slices),
        )
        self.forwards += probe.forwards
        self.refusal = probe.refusal
        if probe.summary is not None:
            self.rows += probe.rows
            self.slices.append(probe.summary)

    def _score(
        self, strategy: Any, copies: torch.Tensor, masks: torch.Tensor, s: _Slice
    ) -> torch.Tensor:
        """Per-copy ``nrmse`` of the strategy's forward on the perturbed copies."""
        from spectramr.core.metrics.registry import get_metric

        k = int(copies.shape[0])
        run_ctx = _expand(s.ctx, k)
        # The measurement enters through the input and, when the context carries it, there.
        for key in ("lr", "measured_kspace"):
            if isinstance(run_ctx.get(key), torch.Tensor):
                run_ctx[key] = copies
        if isinstance(run_ctx.get("mask"), torch.Tensor):
            run_ctx["mask"] = masks.to(run_ctx["mask"].dtype)
        pred = reconstruction_output(strategy._validation_forward(copies, run_ctx))
        config = strategy.config
        if output_range_enforced(config):
            pred = clamp_to_range(pred, enable=True, telemetry=False)
        views = strategy._metric_transform_views(
            pred,
            s.target.expand(k, *s.target.shape[1:]),
            config.validation,
            batch_data=batch_view(s.batch_data, s.index, s.batch, k),
        )
        metric = get_metric("nrmse", device=pred.device)
        return torch.vmap(metric.compute_metric)(views.pred, views.target)
