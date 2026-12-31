"""Per-slice values of a batch's metrics, for the per-slice validation rows.

A validation batch is scored once and every metric reports one batch value, which the pass
aggregation weights by the batch's sample count. A per-slice row needs more: the value each
slice of the batch scores alone. Inside :func:`per_sample_scores` the metrics computer scores
every metric a second time on each slice of a batch of more than one sample, with the same
metric instance and keyword arguments on the slice's views, and returns the batch value as a
:class:`PerSampleValue` that carries the slice values. A slice's value is therefore what the
same call returns on a batch of one holding that slice, so a per-slice row does not depend on
the batch it was scored in.

Only inputs whose leading axis is the batch are cut. A context field whose slicing is not
defined here (a noise covariance, a callable reconstructor, an ensemble indexed on its second
axis) raises at a batch of more than one: guessing which axis is the batch would hand a slice
another slice's operand.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, replace
from typing import Any

import torch

from spectramr.core.metrics import batch_memo
from spectramr.core.metrics.context import MetricContext

__all__ = [
    "PER_SAMPLE_CONTEXT_FIELDS",
    "SHARED_CONTEXT_FIELDS",
    "KnownSampleMean",
    "PerSampleValue",
    "SampleInput",
    "per_sample_scores",
    "sample_inputs",
    "scoring_per_sample",
]

_ACTIVE: ContextVar[bool] = ContextVar("spectramr_per_sample_scores", default=False)

#: ``MetricContext`` fields laid out ``[B, ...]``: each slice gets ``[b:b+1]``.
PER_SAMPLE_CONTEXT_FIELDS: frozenset[str] = frozenset(
    {
        "y_kspace",
        "mask",
        "coil_maps",
        "pred_kspace",
        "acquirable",
        "foreground_mask",
        "ensemble_std",
        "pred_alt",
        "pred_null_guide",
        "alt_kspace",
        "heldout_a",
        "heldout_b",
        "heldout_b_present",
        "mu",
        "residual_free",
        "residual_gate",
        "model_input",
        "bold_design",
        "bold_amplitude",
        "bold_activation",
        "bold_te_s",
        "series_target",
        "series_regions",
        "series_offsets_ppm",
        "series_b1_ut",
    }
)
#: ``MetricContext`` fields that describe the acquisition, not a sample: shared as they are.
SHARED_CONTEXT_FIELDS: frozenset[str] = frozenset(
    {"acceleration", "acq_params", "nr_params", "signal_domain", "flow_masks_move"}
)


class PerSampleValue(float):
    """A batch metric value that also carries its per-slice values, ``samples`` (``[B]``).

    The float is the batch value the computer always reported, so the pass aggregation and
    every consumer that reads a float are unchanged. ``samples`` stays on the device until the
    row writer transfers its column. Arithmetic returns a plain float, which the row writer
    then treats as a batch-level value: a derived column is never passed off as per-slice.
    """

    samples: torch.Tensor

    def __new__(cls, value: float, samples: torch.Tensor) -> PerSampleValue:
        out = super().__new__(cls, value)
        out.samples = samples
        return out

    def __reduce__(self) -> tuple[type[float], tuple[float]]:
        # Across a process boundary only the batch value travels; the rows are written per rank.
        return (float, (float(self),))


class KnownSampleMean(PerSampleValue):
    """The mean over the samples that have a value; a NaN sample has none and carries no weight.

    ``known`` counts the samples behind the mean, by which the pass aggregation weights the
    batch: the pass value is then the same for every batch size, and for a volume whose slices
    were folded into the batch.
    """

    known: float

    @classmethod
    def of(cls, samples: torch.Tensor, *, mean: float, known: float) -> KnownSampleMean:
        """``mean`` of the ``known`` samples of ``samples`` that are not NaN."""
        out = cls(mean, samples)
        out.known = known
        return out


@contextmanager
def per_sample_scores() -> Iterator[None]:
    """Score every metric per slice as well, for the duration of the block."""
    token = _ACTIVE.set(True)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def scoring_per_sample() -> bool:
    """True inside :func:`per_sample_scores`."""
    return _ACTIVE.get()


@dataclass(frozen=True)
class SampleInput:
    """One slice's views of the tensors a ``compute`` call was handed."""

    predictions: torch.Tensor
    targets: torch.Tensor
    phase_source: tuple[torch.Tensor, torch.Tensor]
    slice_range: Any
    kwargs: dict[str, Any]


def _cut(value: torch.Tensor, index: int, n: int, what: str) -> torch.Tensor:
    if value.ndim >= 1 and value.shape[0] == n:
        return value[index : index + 1]
    if value.ndim >= 1 and value.shape[0] == 1:
        return value  # one operand broadcast over the batch
    raise ValueError(
        f"per-slice validation rows: {what} has shape {tuple(value.shape)}, whose leading "
        f"axis is neither the batch ({n}) nor 1, so no slice of it belongs to one sample."
    )


def _cut_shared(value: torch.Tensor, n: int, role: str, what: str) -> list[torch.Tensor]:
    """The ``n`` slices of an input several ``compute`` calls of a batch share, cut once.

    The same view objects come back, so a term of the reference's slice is reused too. Two are
    held: a batch's calls alternate between the k-space reference and its scoring image.
    """
    # Cut from an alias: a view of ``value`` would keep its own key, and the slot, alive.
    alias = value.detach()
    with batch_memo.holding(2):
        return batch_memo.memo(
            f"per_sample:{role}:{n}", lambda: [_cut(alias, b, n, what) for b in range(n)], value
        )


def _context_slices(context: MetricContext, n: int) -> list[MetricContext]:
    cut: dict[str, list[Any]] = {}
    for field in fields(context):
        value = getattr(context, field.name)
        if value is None or field.name in SHARED_CONTEXT_FIELDS:
            continue
        if field.name not in PER_SAMPLE_CONTEXT_FIELDS or not isinstance(value, torch.Tensor):
            raise ValueError(
                f"per-slice validation rows: MetricContext.{field.name} has no per-slice "
                f"definition, so a batch of {n} cannot be scored one slice at a time. Validate "
                "this arm at validation.loader.batch_size: 1."
            )
        what = f"MetricContext.{field.name}"
        cut[field.name] = _cut_shared(value, n, field.name, what)
    return [replace(context, **{k: v[b] for k, v in cut.items()}) for b in range(n)]


def _kwarg_slices(kwargs: Mapping[str, Any], n: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [dict(kwargs) for _ in range(n)]
    for key, value in kwargs.items():
        if isinstance(value, MetricContext):
            for b, ctx in enumerate(_context_slices(value, n)):
                out[b][key] = ctx
        elif isinstance(value, torch.Tensor) and value.ndim > 0:
            raise ValueError(
                f"per-slice validation rows: the metric keyword {key!r} is a tensor of shape "
                f"{tuple(value.shape)} with no per-slice definition. Validate this arm at "
                "validation.loader.batch_size: 1."
            )
    return out


def sample_inputs(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    phase_source: tuple[torch.Tensor, torch.Tensor],
    slice_range: Any,
    kwargs: Mapping[str, Any],
) -> list[SampleInput]:
    """The ``B`` per-slice views of one ``compute`` call's inputs (``B`` from ``predictions``)."""
    n = int(predictions.shape[0])
    per_kwargs = _kwarg_slices(kwargs, n)
    cut_targets = _cut_shared(targets, n, "target", "the target")
    out = []
    for b in range(n):
        out.append(
            SampleInput(
                predictions=_cut(predictions, b, n, "the prediction"),
                targets=cut_targets[b],
                phase_source=(
                    _cut(phase_source[0], b, n, "the complex prediction"),
                    _cut(phase_source[1], b, n, "the complex target"),
                ),
                slice_range=(
                    _cut(slice_range, b, n, "the per-slice data range")
                    if isinstance(slice_range, torch.Tensor) and slice_range.ndim > 0
                    else slice_range
                ),
                kwargs=per_kwargs[b],
            )
        )
    return out
