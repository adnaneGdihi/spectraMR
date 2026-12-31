"""The ``MetricContext`` seam — measurement + priors for no-reference metrics.

Full-reference metrics answer "how close is ``pred`` to ``target``?". A
no-reference (NR) metric has *no* ``target``; it answers "is ``pred``
self-consistent with the acquisition physics and with learned priors?".
That question needs the *measurement* (acquired k-space, sampling mask,
coil maps), the *acquisition geometry* (acceleration, line order), and
optionally *learned assets* (a reconstructor, a diffusion prior, an SSL
encoder). None of those fit the ``(pred, target)`` metric contract.

``MetricContext`` is the single immutable bundle that carries them. It is
passed as an optional keyword to a metric's ``__call__`` — full-reference
metrics ignore it (their ``__call__`` already absorbs ``**kwargs``), so
backward compatibility is total. The registry records, per metric, which
fields it ``needs`` (see :func:`MetricsRegistry.needs`); the validation
loop, the audit ladder, and the sim2rank sweep use that to decide whether
a metric can be computed at all on a given cohort.

The field-name → consumer mapping in the comments is the SSOT for the
``needs=(...)`` tuples passed to ``@register_metric``; keep them in sync.

This module is dependency-free on purpose (only ``torch`` / stdlib) so it
can be imported from ``core/`` without dragging in ``infrastructure``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class MetricContext:
    """Immutable measurement + prior bundle for no-reference metrics.

    Every field is optional: a metric reads only the subset it declared via
    ``@register_metric(..., needs=(...))``. The trailing comment on each
    field lists the metric keys that consume it.
    """

    # --- measurement (forward model y = M F S x + n) ------------------------
    y_kspace: Tensor | None = (
        None  # acquired k-space y    (ndcr, prp_snr, are, csoe, aoqv, hallucination_index)
    )
    mask: Tensor | None = None  # sampling mask M       (ndcr, are, ssel, fmrs)
    coil_maps: Tensor | None = None  # ESPIRiT maps S        (ndcr, csoe, prp_snr)
    acceleration: float | None = None  # R, fixes Delta_R      (are)
    acq_order: Tensor | None = None  # k-space line acq order (aoqv)
    noise_cov: Tensor | None = None  # Sigma for CRLB        (qvcr)
    # The prediction's own coil k-space, linear, in y_kspace's layout (ndcr). Supplied
    # by the strategy that produced it rather than declared in ``needs``: without it
    # ndcr re-projects the coil-combined image, which floors on multi-coil noise.
    pred_kspace: Tensor | None = None
    # [B, H, W] bool: bins on a row and a column the per-coil TARGET k-space has energy in
    # (``acquired_bin_error.acquirable_bins``). Never-acquired phase-encode lines are not
    # "unmeasured" (nse_hall, eta_null, fabrication_excess, null_band_*, the held-out judge).
    # Supplied by the strategy that holds the per-coil target: a coil-combined image smears them.
    acquirable: Tensor | None = None

    # --- multi-contrast / quantitative --------------------------------------
    sibling_contrasts: dict[str, Tensor] | None = (
        None  # {contrast: tensor} (ccsa, ccpr, hallucination_index)
    )
    acq_params: dict[str, Any] | None = None  # TR/TE/FA per contrast (brc, qvcr)

    # --- foreground / region ------------------------------------------------
    foreground_mask: Tensor | None = None  # Omega (psdc, pegc, are, cpge, ssel, savs, ecfd, bnac)

    # --- learned assets -----------------------------------------------------
    reconstructor: Callable[..., Tensor] | None = (
        None  # R(.) (fmrs, aoqv, lrjs, fmed, pedu, prp_snr)
    )
    prior_model: Any | None = None  # diffusion prior (dpst, fitc, ksdp, pfld, hallucination_index)
    encoder: Any | None = None  # SSL encoder    (pmmd, ncpd)
    group_actions: list[Any] | None = None  # G for equivariance (fmed)

    # --- per-metric numeric tunables ----------------------------------------
    # A flat, read-only mapping so a metric can pull its
    # own knob without the schema object leaking into ``core``.
    nr_params: dict[str, Any] | None = None

    # --- stochasticity ------------------------------------------------------
    generator: torch.Generator | None = None  # RNG for stochastic metrics (pedu, fitc, pfld, ...)

    # --- multi-sample ensembles ---------------------------------------------
    ensemble_std: Tensor | None = None  # per-pixel std over N reverse samples (empirical_coverage)

    # --- repeated acquisitions ----------------------------------------------
    # The model's output on a second repetition of the same slice, same layout as
    # the prediction (rep_variance, bias_squared).
    pred_alt: Tensor | None = None
    # The prediction under a placebo guide, linear coil k-space (ring_guide_gain_*).
    pred_null_guide: Tensor | None = None
    # The second repetition itself, as complex coil k-space in y_kspace's layout
    # (rep_cross_error).
    alt_kspace: Tensor | None = None
    # Repetitions neither the input nor read by the model, per-coil k-space in the
    # prediction's frame and layout (data.emit_heldout_repetitions); heldout_b exists
    # only on a group with >= 3 repetitions (heldout_ring_judge).
    heldout_a: Tensor | None = None
    heldout_b: Tensor | None = None
    # [B] per-sample flag: heldout_b is real there (zero-filled where the group had 2 reps).
    heldout_b_present: Tensor | None = None
    # A stochastic sampler's draws (heldout_sampler_judge): members [N, B, C, H, W] complex
    # k-space, their common mean mu [B, C, H, W], and residual_free [B, 1, H, W] bool, the
    # bins the residual may occupy (empty in a ring whose gate is closed on that slice).
    members: Tensor | None = None
    mu: Tensor | None = None
    residual_free: Tensor | None = None
    # [B, 1, H, W] bool: residual_free before calibration (data gate only, independent of kappa).
    residual_gate: Tensor | None = None
    # One repetition's measurement-noise factor in the scoring basis, [B, C, C] or [C, C]
    # complex: noise = factor @ eps, eps ~ CN(0, I) (ring_heldout_energy_score_*).
    member_noise_factor: Tensor | None = None
    # The tensor the model was handed, for metrics that re-run ``reconstructor`` on a
    # transformed copy of it (monotone_remap_invariance).
    model_input: Tensor | None = None
    # Pooled sums of the change probe (change_sensitivity.CHANGE_RULES names the keys).
    change_sums: dict[str, float] | None = None
    # What prediction/target/pred_alt ARE -- 'kspace' or 'image' -- as the caller
    # states it; None leaves the metric's documented default (null_space_residual,
    # rep_variance and the rest of the coil-manifold family read k-space).
    signal_domain: str | None = None
    # --- phase-contrast flow ------------------------------------------------
    # Spacing of the velocity field's spatial axes, in axis order (divergence).
    voxel_size_mm: Tensor | None = None
    # Measurement planes as area-weighted normals, [n_dir, *spatial] in mm^2, so
    # sum(v . plane) is a flow rate in mL/s (mass_conservation, net_flow_error).
    # With flow_masks_move they are [n_dir, T, *spatial] and foreground_mask is [T, *spatial]: a lumen
    # for each heart phase (core.flow_masks).
    inlet_mask: Tensor | None = None
    outlet_mask: Tensor | None = None
    flow_masks_move: bool = False
    # Static tissue, where the true velocity is zero (vnr).
    static_mask: Tensor | None = None
    # --- activation of a simulated BOLD run (bold_amplitude_error, bold_activation_dice) ---
    bold_design: Tensor | None = None  # [B, T, K] true regressors
    bold_amplitude: Tensor | None = None  # [B, K, H, W] fall of R2* of each, 1/s
    bold_activation: Tensor | None = None  # [B, 1, H, W] active voxels
    bold_te_s: Tensor | None = None  # [B] echo time
    # --- a simulated saturation series of I images (saturation_asymmetry_error, _mt_ratio_error) ---
    series_target: Tensor | None = None  # [B, I, H, W] true magnitudes, or [B I, 1, H, W]
    series_regions: Tensor | None = None  # [., 2, H, W] exchanging tissue, lesion
    series_offsets_ppm: Tensor | None = None  # [., I] offset of the train from water
    series_b1_ut: Tensor | None = None  # [., I] its amplitude, 0: no train

    def has(self, *names: str) -> bool:
        """True iff every named field is non-None.

        Used by metrics to validate their declared ``needs`` are satisfied
        before computing, and to raise a precise error (no silent fallback,
        CLAUDE.md pitfall #9) when a required field is missing.
        """
        return all(getattr(self, n, None) is not None for n in names)

    def require(self, metric_key: str, *names: str) -> None:
        """Raise ``ValueError`` if any named field is missing.

        Preferred over a silent ``return nan`` inside a metric — an NR metric
        listed in the config but starved of its measurement context is a
        wiring bug the audit ladder should surface, not paper over.
        """
        missing = [n for n in names if getattr(self, n, None) is None]
        if missing:
            raise ValueError(
                f"metric {metric_key!r} requires MetricContext fields {missing} "
                f"but they were not supplied. Wire data.retain_kspace / coil maps "
                f"(see config_health_checker.check_nr_metric_context_wired)."
            )

    @classmethod
    def from_kwargs(cls, kwargs: dict[str, Any]) -> MetricContext:
        """Build a context from loose ``**kwargs`` (engine back-compat).

        The legacy sim2rank engine and ``GFactor``-style metrics pass
        ``sensitivity_maps=`` / ``acceleration=`` / ``y_kspace=`` as flat
        keyword arguments. This collects any field-named entries so an NR
        metric can accept either an explicit ``context=`` or the loose form.
        Unknown keys are ignored.
        """
        known = {f.name for f in fields(cls)}
        # Accept the common ``sensitivity_maps`` alias for ``coil_maps``.
        if "sensitivity_maps" in kwargs and "coil_maps" not in kwargs:
            kwargs = {**kwargs, "coil_maps": kwargs["sensitivity_maps"]}
        return cls(**{k: v for k, v in kwargs.items() if k in known})


def resolve_context(context: MetricContext | None, kwargs: dict[str, Any]) -> MetricContext:
    """Return ``context`` if given, else assemble one from loose ``kwargs``.

    The one-liner every NR metric uses at the top of ``__call__`` so it works
    whether the caller threads an explicit ``MetricContext`` (validation loop,
    in-package sim2rank) or flat keyword arguments (legacy engine).
    """
    if isinstance(context, MetricContext):
        return context
    return MetricContext.from_kwargs(kwargs)


__all__ = ["MetricContext", "resolve_context"]
