"""Long class-level literals of DiffusionTrainingStrategy, kept out of its body."""

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.acquired_bin_error import ACQUIRED_NAME, UNACQUIRED_NAME
from spectramr.core.metrics.heldout_ring_judge import HELDOUT_RING_METRICS
from spectramr.core.metrics.heldout_sampler_judge import SAMPLER_JUDGE_METRICS
from spectramr.core.metrics.heldout_selector import COMPOSITES as HELDOUT_COMPOSITES
from spectramr.core.metrics.guide_gain import GUIDE_GAIN_METRICS
from spectramr.core.metrics.input_noise_gain import INPUT_NOISE_GAIN_METRICS
from spectramr.core.metrics.ring_power_metrics import RING_METRICS
from spectramr.core.metrics.unobservable_error_metrics import UNOBSERVABLE_METRICS
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    _MEASUREMENT_AWARE_METRIC_NAMES,
    _ZF_NORMALISED_BAND_METRICS,
)
from spectramr.infrastructure.training.strategies.measured_map_scoring import declared_measured_keys
from spectramr.models.capabilities import StrategyCapabilities

#: The rung state a validation step leaves behind; a twin level must not write to it.
HELD_OUT_RESTORES: tuple[str, ...] = (
    "_last_cascade_rows",
    "_zf_measurement",
    "_rung_mask",
    "_rung_input_fingerprint",
    "_rung_acquired",
    "_rung_measured_maps",
)


#: Validation keys this strategy writes itself, outside the MetricsRegistry
#: computer (cohort review 2026-09-02, T0.5): the multi-sample ensemble's
#: per-rung spread and coverage, in the concrete spellings the default
#: (2, 8, 32) cascade and ``_stamp_accel_mean`` produce. A name FAMILY
#: cannot be declared today (#1733), so a custom ``validation.cascade.levels``
#: ladder mints suffixed keys this set does not list -- the audit witness
#: strips the ``_<R>x`` suffix before resolving, the metrics mixin's exact
#: match does not. ``empirical_coverage`` is ALSO a registered metric, so its
#: bare name resolves through the registry; the suffixed spellings are here
#: for the mixin. Declaring a non-empty set flips both gates from an INFO
#: census line to an error for every arm that resolves to this class (140
#: on 2026-09-03, all clean).
DIFFUSION_CAPABILITIES = StrategyCapabilities(
    paradigm="diffusion",
    emitted_metrics=frozenset(
        {
            "val_ensemble_std_mean",
            "val_ensemble_std_mean_2x",
            "val_ensemble_std_mean_8x",
            "val_ensemble_std_mean_32x",
            "val_ensemble_std_mean_mean",
            "val_empirical_coverage",
            "val_empirical_coverage_2x",
            "val_empirical_coverage_8x",
            "val_empirical_coverage_32x",
            "val_empirical_coverage_mean",
            "val_hfen_vs_zf_mean",
            "val_hfen_vs_zf_mean_partial",
            "val_guarded_ring_fidelity_mean",
            "val_guarded_ring_fidelity_mean_partial",
            "val_guarded_hfen_vs_zf_mean",
            "val_guarded_hfen_vs_zf_mean_partial",
            "val_selection_guard_tripped",
            # Written per guarded rung as ``_<R>x``; the witness strips that suffix, so the
            # bare name covers whatever ``validation.selection.guard_accelerations`` declares.
            "val_selection_guard_excess",
            *(
                f"val_{m}_vs_zf_mean{sfx}"
                for m in _ZF_NORMALISED_BAND_METRICS
                for sfx in ("", "_partial")
            ),
        }
    )
    # The ``validation.scoring.measurement_maps`` family, bare spellings: the
    # witness strips the ``_<R>x`` / ``_mean`` suffix before resolving.
    | declared_measured_keys(_MEASUREMENT_AWARE_METRIC_NAMES),
    lifecycle_stage=LifecycleStage.OBJECTIVE,
)


#: Fraction of prediction elements that may sit above the target's peak
#: magnitude before validation says so out loud. A diverged or untrained
#: sampler pushes this to 1.0 — every pixel brighter than the brightest
#: pixel of the ground truth, which renders as a featureless white field.
_PRED_SCALE_WARN_FRACTION: float = 0.5


#: Metrics the zero-filled baseline is graded on. INTERSECTED with the
#: arm's own configured specs, never added to them: a ``val_zf_hfen`` with
#: no ``val_hfen`` beside it has nothing to be compared against, and the
#: baseline exists only to answer "did the model beat the measurement on
#: the axes this arm is already graded on?". Deliberately two cheap
#: full-reference metrics -- validation already dominates wall clock on
#: this paradigm, and a second pass over an arm's whole metric set would
#: mean a second LPIPS/FID-class evaluation per rung per batch.
_ZF_BASELINE_METRICS: tuple[str, ...] = ("psnr", "robust_mri_psnr", "hfen")


#: Per-rung keys the validation ensemble writes (``val_<name>``, then
#: ``_<R>x`` by the cascade and ``_mean`` by ``_stamp_accel_mean``).
_ENSEMBLE_METRICS: tuple[str, ...] = ("ensemble_std_mean", "empirical_coverage")


#: Measurement-aware metrics the t=0 probe keeps. Its all-ones mask leaves no unmeasured
#: band, but the acquired-bin error is defined there (padding is excluded by the target) and
#: reads how far the pre-DC prediction denoises the acquired bins; its ``zf`` twin is the
#: input's own noise floor.
_T0_PROBE_KEPT_METRICS: tuple[str, ...] = (ACQUIRED_NAME,)


#: The subset of ``_MEASUREMENT_AWARE_METRICS`` scored on the per-coil complex k-space
#: rather than on the SENSE-adjoint images, because hard consistency pins acquired bins
#: exactly and a coil-combined image re-transformed to k-space mixes them with the rest.
_K_SPACE_METRICS: tuple[str, ...] = (
    ACQUIRED_NAME,
    UNACQUIRED_NAME,
    *RING_METRICS,
    *HELDOUT_RING_METRICS,
    *HELDOUT_COMPOSITES,
    *SAMPLER_JUDGE_METRICS,
    *INPUT_NOISE_GAIN_METRICS,
    *GUIDE_GAIN_METRICS,
    *UNOBSERVABLE_METRICS,
)
