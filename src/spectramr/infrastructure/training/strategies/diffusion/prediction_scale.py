"""Prediction-scale and image-step helpers of DiffusionTrainingStrategy."""

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration


def _measure_prediction_scale(
    pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12
) -> dict[str, float]:
    """Describe where the prediction's magnitudes sit relative to the target's.

    Replaces the truth-leaking clamp that used to bound ``pred`` by
    ``1.1 * target.abs().max()``. Nothing here modifies a tensor — the
    point is to *report* a scale mismatch so a diverged model shows up in
    the metrics and the log instead of being flattened into a plausible
    looking constant.

    ``pred_above_target_fraction`` is the discriminating number: it is the
    share of prediction elements strictly brighter than the brightest
    element of the target. At ``1.0`` every pixel exceeds the target's
    peak, which is exactly the uniformly-white render observed for
    experiment_11_attention_none on 2026-08-18.

    Magnitudes are compared via ``abs()`` for both real-stacked and
    complex tensors, because that is the quantity the render path
    (``kspace_to_image`` → coil RSS) and the image metrics actually see.

    ``pred_target_optimal_gain`` is the least-squares scale ``<|p|,|t|>/<|p|,|p|>``
    over every element of these metric-view magnitudes, background included: a
    phase-blind whole-image ratio, not the Wiener DC layer's gain ``alpha`` (which
    is fitted per sample on complex measured k-space bins near the centre).
    """
    pred_mag = pred.detach().abs()
    target_mag = target.detach().abs()

    # Compare in the tensors' own dtypes, then widen the 0-dim scalars for
    # the arithmetic below. Validation may run the sampler under autocast,
    # and in fp16 ``eps`` underflows to exactly zero -- the guard on the
    # ratio would divide by 0 and report ``inf`` for a silent target
    # instead of a large finite number. Widening a scalar is free;
    # widening ``pred_mag`` would not be.
    above_fraction = (pred_mag > target_mag.max()).sum() / pred_mag.numel()

    pred_abs_max = pred_mag.max().float()
    pred_abs_min = pred_mag.min().float()
    target_abs_max = target_mag.max().float()

    # ``pred_target_scale_ratio`` and ``pred_above_target_fraction`` are both
    # driven by the PEAK, so neither can see a deficit spread evenly over the
    # image. Measured on experiment_11_attention_none's own saved validation
    # case at R=32: scale ratio 1.075 and above-fraction ~0 -- both in band --
    # on a reconstruction carrying 0.295 of the target's energy, i.e. a 3.4x
    # deficit. These two are the second moment and the projection that do see
    # it, and they are what a "beat zero-filling by a scalar" result shows up
    # in: a single global gain of 1.59 (R=8) / 1.71 (R=32) recovered as much
    # PSNR as that arm's entire reported advantage over the baseline.
    pred_energy = pred_mag.pow(2).sum().float()
    target_energy = target_mag.pow(2).sum().float()
    # argmin_a ||a*pred - target||^2. 1.0 on an honestly-scaled prediction;
    # >1 means the prediction is under-scaled by that factor.
    optimal_gain = (pred_mag * target_mag).sum().float() / pred_energy.clamp(min=eps)

    # One device sync, not seven: validation runs per cascade level per
    # batch, and this is a diagnostic, not a reason to stall the queue.
    keys = (
        "pred_abs_max",
        "pred_abs_min",
        "target_abs_max",
        "pred_target_scale_ratio",
        "pred_above_target_fraction",
        "pred_target_energy_ratio",
        "pred_target_optimal_gain",
    )
    values = torch.stack(
        [
            pred_abs_max,
            pred_abs_min,
            target_abs_max,
            pred_abs_max / target_abs_max.clamp(min=eps),
            above_fraction.float(),
            pred_energy / target_energy.clamp(min=eps),
            optimal_gain,
        ]
    ).tolist()
    return dict(zip(keys, values, strict=True))


def _resolve_federated_target_start(
    marker: "torch.Tensor | int | None",
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> int | None:
    """Validate and normalize the federated cross-contrast split marker.

    The M4Raw cross-contrast dataset publishes
    ``federated_target_channel_start`` on the subject (see
    :class:`spectramr.data.plane.datasets.m4raw.M4RawRepetitionDataset`,
    cross-contrast branch). When that boundary is forwarded into the
    validation logger, the visualization can slice the prediction /
    target tensors at the split so the RSS only mixes coils within
    one contrast — otherwise the saved PNG superimposes T1 and T2/FLAIR
    anatomy, which is exactly the experiment_11 mosaic doubled-target
    finding from 2026-05-13.

    Returns ``None`` when the marker is absent, malformed, mixes
    federated and single-contrast samples within a batch, or points
    outside the tensor shape. ``None`` means "render the full stack" —
    the historical behaviour, preserved for backwards compatibility.
    """
    if marker is None:
        return None
    # Per-sample scalar arrives as a 0-d tensor; a stacked batch arrives
    # as a 1-d tensor. All entries should agree because the dataset
    # emits the same boundary for every cross-contrast sample. If they
    # disagree the batch mixed two dataset modes, and a single slice
    # can't honour both — fall back to rendering the full stack.
    if isinstance(marker, torch.Tensor):
        vals = marker.flatten().tolist()
        if not vals:
            return None
        start = int(vals[0])
        if any(int(v) != start for v in vals[1:]):
            return None
    else:
        start = int(marker)
    # Validate against tensor shapes — a stale or mis-collated boundary
    # would otherwise produce an empty slice or silent index errors.
    if start <= 0 or start >= predictions.shape[1] or start >= targets.shape[1]:
        return None
    return start


def _validation_image_step(self) -> int:
    """The step label for saved validation renders: the TRAINING iteration.

    Never ``validation_step_count`` (issue #585). That counter increments once per
    cascade LEVEL, so the previous ``step = validation_step_count; if step == 0:
    step = resolve_loop_iteration(self)`` told the truth only for whichever level
    happened to observe the counter at 0. One validation event at iteration 3000
    wrote R2x as ``step003000`` but R8x/R32x as ``step000001`` / ``step000002``;
    and because the counter never returns to 0, every subsequent event mislabelled
    all three.

    Anything that sorts these renders by step then reads the later cascade levels
    as the OLDEST files on disk -- the #425/#427 failure class, and the reason the
    R32x renders looked like an untrained snapshot when they were iteration-3000
    outputs.
    """
    return int(resolve_loop_iteration(self))
