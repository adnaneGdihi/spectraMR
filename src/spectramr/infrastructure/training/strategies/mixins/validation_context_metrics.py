"""The context-needing validation metrics, computed as ``val_<name>``.

Split out of ``validation_context``: :func:`compute_context_metrics` builds each
``MetricContext`` from the batch fields that module reads.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.sense_image_metrics import SENSE_METRIC_NAMES

from .validation_context import alternate_input, fold_depth, sampling_mask
from .validation_measurement import coil_maps, measured_kspace, measurement_operands

__all__ = ["CERTIFICATE_METRICS", "compute_context_metrics"]


#: The reference-free certificate (PAPER.md § 3): read on the model's raw output
#: even when `coil_manifold_projection` is on, because a residual measured after
#: projecting is identically zero. Every other context metric grades the output
#: the arm reports, projected when the knob says so.
CERTIFICATE_METRICS: frozenset[str] = frozenset(
    {"null_space_residual", "null_space_residual_fraction"}
)


def compute_context_metrics(
    computer: Any,
    names: tuple[str, ...],
    prediction: torch.Tensor,
    target: torch.Tensor,
    input_batch: torch.Tensor,
    batch_data: Any,
    model_config: Any,
    forward: Callable[[torch.Tensor], torch.Tensor],
    projected: Callable[[torch.Tensor], torch.Tensor] | None = None,
    *,
    signal_domain: str,
    image_prediction: torch.Tensor | None = None,
    noise_cov: torch.Tensor | None = None,
    loaded_input: torch.Tensor | None = None,
) -> dict[str, float]:
    """The context-needing metrics as ``val_<name>``.

    ``prediction`` is the model's raw output, in ``signal_domain`` -- passed by
    the caller because a strategy may hand these metrics its output re-expressed
    (an image network's ``F S x_hat``), which ``model.output_type`` would
    misname. ``forward`` must return the same representation. The certificate metrics
    (``CERTIFICATE_METRICS``) read it as is; the others read ``projected(prediction)``
    when a projection is given, and ``pred_alt`` goes through the same projection,
    so the repetition-based decomposition describes the estimator the arm reports.
    ``forward`` runs the model on ``input_alt`` and is called only when a
    configured metric needs ``pred_alt``, or handed as ``reconstructor`` to a
    metric that declares it: a second validation forward nothing reads would
    double the cost for no column. ``noise_cov`` is the caller's
    ``validation_noise.validation_noise_covariance``, in the scored tensors' units.
    ``input_batch`` is what the model received; ``loaded_input`` (default: the same tensor) is the
    batch as the loader delivered it, the layout the measurement and the repetitions are read in.
    """
    loaded = input_batch if loaded_input is None else loaded_input
    # The batch's own coil maps: the noise term, the NEX floor and the certificate
    # all read the maps the arm trained on (the input-repetition store, #2510).
    kept = measurement_operands(batch_data, loaded)
    maps, _ = coil_maps(batch_data, prediction)
    if model_config.input_type == "kspace":
        y_kspace = measured_kspace(loaded)
    else:
        # An image-input arm has y only where data.coils.keep_measurement kept it.
        y_kspace = None if kept is None else kept.y_kspace
    mask = None
    if any("mask" in MetricsRegistry.needs(name) for name in names):
        mask = sampling_mask(batch_data, loaded)
        if mask is None:
            raise ValueError(
                f"{[n for n in names if 'mask' in MetricsRegistry.needs(n)]} need the "
                "sampling mask, and the validation batch carries no `mask`. Route the "
                "arm through the loader's Cartesian masking (data.trajectory: cartesian)."
            )
    wants_noise = [n for n in names if "noise_cov" in MetricsRegistry.needs(n)]
    if wants_noise and noise_cov is None:
        raise ValueError(
            f"{wants_noise} need the noise covariance in the scored units, and the caller "
            "supplied none (validation_noise.validation_noise_covariance)."
        )
    pred_alt = None
    if any("pred_alt" in MetricsRegistry.needs(name) for name in names):
        alt = alternate_input(batch_data, loaded)
        if alt is None:
            raise ValueError(
                f"{[n for n in names if 'pred_alt' in MetricsRegistry.needs(n)]} need the "
                "model's output on a second repetition, and the validation batch carries "
                "no `input_alt`. Set data.emit_alternate_input: true."
            )
        with torch.no_grad():
            pred_alt, _ = fold_depth(forward(alt))
        # A forward that ignores its input returns the same tensor on both
        # repetitions, and rep_variance would read 0. An all-zero output (a slice
        # whose coil maps are zero everywhere, projected) is identical on both
        # legitimately and leaves its map-based metrics undefined, so it is not
        # taken as that defect. Two host reads per validation batch, outside the
        # training step, and only when a pred_alt metric is configured.
        if torch.equal(pred_alt, prediction) and bool(torch.count_nonzero(prediction)):
            raise ValueError(
                "the model's output on `input_alt` equals its output on `input`, so the "
                "repetition metrics would read zero variance. The validation forward "
                "ignores the input it is handed (it reads the measurement from the batch "
                "context); drop rep_variance/bias_squared/emit_alternate_input for this "
                "arm until the forward runs on the alternate repetition."
            )
    alt_kspace = None
    if any("alt_kspace" in MetricsRegistry.needs(name) for name in names):
        alt = alternate_input(batch_data, loaded)
        if alt is None or model_config.input_type != "kspace":
            raise ValueError(
                f"{[n for n in names if 'alt_kspace' in MetricsRegistry.needs(n)]} need a "
                "second repetition in k-space: set data.emit_alternate_input: true on an "
                f"arm whose input_type is 'kspace' (got {model_config.input_type!r})."
            )
        alt_kspace = measured_kspace(alt)
    certificate = tuple(n for n in names if n in CERTIFICATE_METRICS)
    sense = tuple(n for n in names if n in SENSE_METRIC_NAMES)
    graded = tuple(n for n in names if n not in CERTIFICATE_METRICS and n not in SENSE_METRIC_NAMES)
    computed: dict[str, float] = {}
    if certificate:
        context = MetricContext(
            coil_maps=maps,
            y_kspace=y_kspace,
            pred_alt=pred_alt,
            alt_kspace=alt_kspace,
            mask=mask,
            signal_domain=signal_domain,
        )
        computed.update(computer.compute(prediction, target, only=certificate, context=context))
    if graded:
        if projected is not None:
            prediction = projected(prediction)
            if pred_alt is not None:
                pred_alt = projected(pred_alt)
        needed = {need for name in graded for need in MetricsRegistry.needs(name)}
        reruns = "model_input" in needed
        if reruns and model_config.input_type != "image":
            raise ValueError(
                f"{list(graded)} transform the model input's intensities, and this arm's "
                f"input_type is {model_config.input_type!r}, not 'image'."
            )
        context = MetricContext(
            coil_maps=maps,
            y_kspace=y_kspace,
            pred_alt=pred_alt,
            alt_kspace=alt_kspace,
            mask=mask,
            signal_domain=signal_domain,
            reconstructor=forward if "reconstructor" in needed else None,
            model_input=input_batch if reruns else None,
            noise_cov=noise_cov,
        )
        computed.update(computer.compute(prediction, target, only=graded, context=context))
    if sense:
        # The projected output when the arm projects, as for every graded metric,
        # combined with the batch's maps. An image network's output is already one
        # combined image: re-expanding it through the maps and combining again
        # would score |S^H S x_hat|, not x_hat.
        graded_prediction = (
            projected(prediction) if projected is not None and not graded else prediction
        )
        if image_prediction is not None:
            graded_prediction = image_prediction
        context = MetricContext(
            coil_maps=coil_maps(batch_data, graded_prediction)[0],
            signal_domain=signal_domain,
        )
        computed.update(computer.compute(graded_prediction, target, only=sense, context=context))
    return {f"val_{key}": value for key, value in computed.items()}
