"""Measurement-aware validation metrics of DiffusionTrainingStrategy."""

import dataclasses
from typing import Any

import torch

from spectramr.core.metrics.acquired_bin_error import shared_acquirable_bins
from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.guide_gain import GUIDE_GAIN_METRICS, guide_gain_sum_columns
from spectramr.core.metrics.heldout_ring_judge import judge_sum_columns
from spectramr.core.metrics.heldout_sampler_judge import SAMPLER_JUDGE_METRICS, sampler_sum_columns
from spectramr.core.metrics.heldout_selector import with_constituents
from spectramr.core.metrics.input_noise_gain import INPUT_NOISE_GAIN_METRICS, gain_sum_columns
from spectramr.core.metrics.offgrid_partition import relabel_offgrid_metrics
from spectramr.core.metrics.scalar_transfer import fuse_to_host


#: The registered metrics that read the measurement context.
#:
#: ``only=`` is an INTERSECTION with the computer's configured specs, never a
#: widening (``core/metrics/computer.py``), and the validation computer is
#: configured from ``validation.scoring.compute`` -- NOT ``metrics.compute``,
#: which this comment named until 2026-09-16 and which reaches the *training*
#: computer only. An arm that opted in through the documented key therefore
#: intersected to the empty set and got nothing, silently, while
#: ``kspace_filling/PAPER.md`` advertised these numbers as reported.
#:
#: Every name here must also be excluded from the context-free write-back in
#: ``_compute_validation_metrics``; ``_measurement_aware_metrics`` is the sole
#: owner of these keys (non-negotiable 17), because the context-free pass
#: computes the same names as ``nan``.
def routes_context_metric(cls, name: str) -> bool:
    """Diffusion hands context only to the trust functionals below (see the audit check)."""
    return name in cls._MEASUREMENT_AWARE_METRICS


def _measurement_aware_metrics(
    self,
    pred_kspace: torch.Tensor,
    target_kspace: torch.Tensor,
    measured_kspace: torch.Tensor,
    computer: Any,
    mask: torch.Tensor | None = None,
    smaps: torch.Tensor | None = None,
    references: dict[str, Any] | None = None,
    *,
    score_sampler: bool = False,
) -> dict[str, float]:
    """The trust functionals in ``_MEASUREMENT_AWARE_METRICS``, with context.

    ``score_sampler`` scores the sampler judge (only the model's own pass: its value reads
    the residual members, not the prediction); there a missing ``members`` raises.

    ``smaps`` overrides the strategy's own maps (the measured-map family);
    ``None`` keeps them. ``references`` holds the held-out repetitions
    (``heldout_a``/``heldout_b``/``heldout_b_present``) on the prediction's scale;
    the judge metrics raise without them.

    The registry has carried these since the trust-functional work, but
    nothing on the training-validation path ever built the
    :class:`~spectramr.core.metrics.context.MetricContext` they need, so a
    config that listed them got ``nan``. The images are the complex
    SENSE-adjoint reconstructions (the null-space projector needs the phase,
    which the arm's magnitude transform discards).

    ``mask`` is the rung's DECLARED support, stashed by
    ``_generate_validation_prediction``. When it is absent the support is
    inferred from the measurement's non-zeros and that is **logged**, not
    assumed silently: on M4Raw the inferred support is wrong by the 195-of-256
    readout window (~24.5% structural zeros), which every null-band metric
    would then read as invented content.

    ``pred_kspace`` is also handed over as it is, before the coil combine, so
    ``ndcr`` takes its residual coil by coil (#2316). The three k-space tensors
    arrive linear and on one scale: ``_compute_validation_metrics`` decompresses
    them together against the target before calling here.
    """
    from spectramr.core.metrics.context import MetricContext
    from spectramr.core.metrics.nr_consistency import _as_complex_image
    from spectramr.infrastructure.physics.fft_ops import sense_adjoint

    wanted = tuple(self._MEASUREMENT_AWARE_METRICS)
    measured_c = _as_complex_image(measured_kspace)
    if mask is None:
        self.logging_service.log_warning(
            "[Validation Metrics] no rung mask was stashed; inferring the "
            "sampling support from the measurement's non-zeros. On a corpus "
            "with a partial readout window (M4Raw: 195 of 256 columns) the "
            "inferred support counts structural zeros as unacquired lines, so "
            f"{', '.join(wanted)} read low-biased for this batch."
        )
        mask = (measured_c.abs() > 0).any(dim=1, keepdim=True).to(torch.float32)
    else:
        mask = mask.detach()
        if torch.is_complex(mask):
            mask = mask.real
        mask = mask.to(dtype=torch.float32, device=measured_c.device)
        if mask.dim() == 4 and mask.shape[1] != 1:
            mask = mask.any(dim=1, keepdim=True).to(torch.float32)
    if smaps is None:
        smaps = self._select_batch_compatible_smaps(pred_kspace.shape[0])
    pred_c = _as_complex_image(pred_kspace)
    pred_img = sense_adjoint(pred_c, smaps=smaps)
    # The baseline and the model pass grade one target. Built from an alias, so that neither
    # value is, or views, the tensor it is keyed on.
    target_c = memo(
        "measurement_target_kspace",
        lambda: _as_complex_image(target_kspace.detach()),
        target_kspace,
    )
    target_img = memo(
        "measurement_target_image",
        lambda: sense_adjoint(target_c, smaps=smaps),
        target_kspace,
        smaps,
    )
    refs = references or {}
    held = {k: _as_complex_image(refs[k]) for k in ("heldout_a", "heldout_b") if k in refs}
    context = MetricContext(
        mask=mask,
        y_kspace=measured_c,
        coil_maps=smaps,
        pred_kspace=pred_c,
        acquirable=shared_acquirable_bins(target_c),
        heldout_a=held.get("heldout_a"),
        heldout_b=held.get("heldout_b"),
        heldout_b_present=refs.get("heldout_b_present"),
        noise_cov=getattr(self, "_scoring_noise_cov", None),
    )
    image_wanted = tuple(n for n in wanted if n not in self._K_SPACE_METRICS)
    out = dict(computer.compute(pred_img, target_img, only=image_wanted, context=context))
    # Second pass on the linear per-coil k-space, same mask. ``only`` intersects the
    # configured specs, so an arm that lists neither bin metric computes nothing here.
    # The input-noise and guide gains are scored below, each on its own pair of outputs.
    k_space_names = tuple(
        n
        for n in self._K_SPACE_METRICS
        if n not in INPUT_NOISE_GAIN_METRICS
        and n not in GUIDE_GAIN_METRICS
        and (score_sampler or n not in SAMPLER_JUDGE_METRICS)
    )
    if score_sampler:
        context = dataclasses.replace(
            context,
            members=refs.get("members"),
            mu=refs.get("mu"),
            residual_free=refs.get("residual_free"),
            residual_gate=refs.get("residual_gate"),
            member_noise_factor=refs.get("member_noise_factor"),
            generator=refs.get("noise_generator"),
        )
    k_space = dict(
        computer.compute(
            pred_c,
            target_c,
            only=k_space_names,
            context=context,
        )
    )
    out.update(k_space)
    # The pooling sums, so the pass value is a ratio of sums (pooled_ratio).
    sums = judge_sum_columns(with_constituents(tuple(k_space)), pred_c, context)
    sums.update(sampler_sum_columns(tuple(k_space), context))
    second = refs.get("pred_alt")
    if second is not None:
        # f(y1) is the pre-DC proposal (``gain_first``); a baseline passes none and is f.
        first = _as_complex_image(refs.get("gain_first", pred_kspace))
        gain_ctx = dataclasses.replace(
            context, pred_kspace=first, pred_alt=_as_complex_image(second)
        )
        gain = dict(
            computer.compute(
                first,
                target_c,
                only=tuple(INPUT_NOISE_GAIN_METRICS),
                context=gain_ctx,
            )
        )
        out.update(gain)
        sums.update(gain_sum_columns(tuple(gain), first, gain_ctx))
    null_guide = refs.get("pred_null_guide")
    if null_guide is not None:
        # f(g) and f(g') are both pre-DC proposals; the target is the measurement's own.
        guided = _as_complex_image(refs["guide_first"])
        guide_ctx = dataclasses.replace(
            context, pred_kspace=guided, pred_null_guide=_as_complex_image(null_guide)
        )
        guide = dict(
            computer.compute(guided, target_c, only=tuple(GUIDE_GAIN_METRICS), context=guide_ctx)
        )
        out.update(guide)
        sums.update(guide_gain_sum_columns(tuple(guide), guided, target_c, guide_ctx))
    out.update(zip(sums, fuse_to_host(list(sums.values())), strict=True))
    if self._process_degrades_off_grid():
        # The mask was the trajectory's grid coverage, not a measured support.
        return relabel_offgrid_metrics(out, self._configured_validation_metrics())
    return out


def _process_degrades_off_grid(self) -> bool:
    """Whether the generator's forward process acquires off the grid."""
    gen = getattr(self, "generator_model", None)
    gen = getattr(gen, "module", gen)
    # ``is True``: a mock host's auto-attribute must not read as off-grid.
    return getattr(getattr(gen, "kspace_process", None), "degrades_off_grid", False) is True
