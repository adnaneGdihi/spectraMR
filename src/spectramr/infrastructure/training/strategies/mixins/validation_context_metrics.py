"""The context-needing validation metrics, computed as ``val_<name>``.

Split out of ``validation_context``: :func:`compute_context_metrics` builds each
``MetricContext`` from the batch fields that module reads.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch

from spectramr.core.metrics.change_sensitivity import change_sum_columns
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.sense_image_metrics import SENSE_METRIC_NAMES

from .validation_bold import bold_fields
from .validation_change import change_sums, wants_change
from .validation_context import (
    alternate_input,
    earlier_visit,
    fold_depth,
    sampling_mask,
    unread_repetition,
)
from .validation_measurement import (
    coil_maps,
    measured_kspace,
    measurement_operands,
    simulated_kspace,
)
from .validation_saturation import saturation_fields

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
    change_probe: Any = None,
    reads_kspace: bool = False,
    simulated_scan: bool = False,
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
    ``reads_kspace`` states that this layout is coil k-space, which the change probe adds to.
    ``simulated_scan`` states that the batch holds one simulated measurement per image.
    """
    loaded = input_batch if loaded_input is None else loaded_input
    # The batch's own coil maps: the noise term, the NEX floor and the certificate
    # all read the maps the arm trained on (the input-repetition store, #2510).
    kept = measurement_operands(batch_data, loaded)
    maps, _ = coil_maps(batch_data, prediction)
    if model_config.input_type == "kspace":
        y_kspace = measured_kspace(loaded)
    elif simulated_scan and kept is None:
        y_kspace = simulated_kspace(batch_data, prediction)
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
    changes = wants_change(names)
    if changes and (change_probe is None or not reads_kspace or signal_domain != "kspace"):
        raise ValueError(
            "the change metrics need validation.scoring.change_probe on an arm that reads k-space "
            f"and whose graded output is k-space; got reads_kspace {reads_kspace}, graded domain "
            f"{signal_domain!r}, change_probe {'set' if change_probe else 'not set'}."
        )
    pred_alt = None
    # A probe against the fully sampled earlier visit has no second reconstruction to read.
    earlier_scans = change_probe.earlier_scans if changes else 0
    reads_alt = [
        n
        for n in names
        if "pred_alt" in MetricsRegistry.needs(n) and not (earlier_scans and wants_change((n,)))
    ]
    if reads_alt:
        alt = alternate_input(batch_data, loaded)
        if alt is None:
            raise ValueError(
                f"{reads_alt} need the "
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
    heldout_a = None
    if any("heldout_a" in MetricsRegistry.needs(name) for name in names):
        heldout_a = measured_kspace(unread_repetition(batch_data, loaded))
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
            heldout_a=heldout_a,
            mask=mask,
            signal_domain=signal_domain,
        )
        computed.update(computer.compute(prediction, target, only=certificate, context=context))
    if graded:
        if projected is not None:
            prediction = projected(prediction)
            if pred_alt is not None:
                pred_alt = projected(pred_alt)
        sums = None
        if changes:

            def graded_forward(x: torch.Tensor) -> torch.Tensor:
                out = fold_depth(forward(x))[0]
                return out if projected is None else projected(out)

            if earlier_scans:
                full = measured_kspace(earlier_visit(batch_data, loaded, earlier_scans))
                visits, outputs = (full, loaded), (full, prediction)
            else:
                visits, outputs = (loaded, alt), (prediction, pred_alt)
            sums = change_sums(
                names,
                change_probe,
                graded_forward,
                visits=visits,
                outputs=outputs,  # ty: ignore[invalid-argument-type]
                unread=heldout_a,  # ty: ignore[invalid-argument-type]
                maps=maps,
            )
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
            heldout_a=heldout_a,
            mask=mask,
            signal_domain=signal_domain,
            reconstructor=forward if "reconstructor" in needed else None,
            model_input=input_batch if reruns else None,
            noise_cov=noise_cov,
            change_sums=sums,
            **bold_fields(graded, batch_data, prediction),
            **saturation_fields(graded, batch_data, target, maps),
        )
        # A metric that compares its own reruns with pred_alt needs the same projection on them.
        paired = tuple(
            n
            for n in graded
            if projected is not None
            and {"reconstructor", "pred_alt"} <= set(MetricsRegistry.needs(n))
        )
        alone = tuple(n for n in graded if n not in paired)
        if alone:
            computed.update(computer.compute(prediction, target, only=alone, context=context))
        if paired:
            context = replace(context, reconstructor=lambda x: projected(forward(x)))
            computed.update(computer.compute(prediction, target, only=paired, context=context))
        if sums is not None:
            computed.update(change_sum_columns(names, sums, prediction.shape[0]))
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
