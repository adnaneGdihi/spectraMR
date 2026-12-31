"""Validation configuration schema."""

import math
from itertools import pairwise
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .change_probe import ChangeProbeConfigSchema
from .data.loader import DEFAULT_DEVICE_PREFETCH, validate_device_prefetch
from .enums import SelectionRule, TwinSeverityAxis
from .held_out import HeldOutTwinConfigSchema
from .renames import (
    RENAMES,
    folded_input_keys,
    folded_input_paths,
    reject_renamed_keys,
)
from .residual_sampling import ResidualSamplingConfigSchema
from .sampler_sweep import SamplerSweepConfigSchema

__all__ = [
    "HallucinationTestConfig",
    "ValidationCascadeConfigSchema",
    "ValidationConfigSchema",
    "ValidationGatesConfigSchema",
    "ValidationLoaderConfigSchema",
    "ValidationSamplingConfigSchema",
    "ValidationScheduleConfigSchema",
    "ValidationScoringConfigSchema",
    "ValidationSelectionConfigSchema",
    "ValidationVisualizationConfigSchema",
    "validation_declared_off",
]

#: New sub-blocks are born strict. The parent stays `forbid` too, so an
#: unmigrated key that the fold table forgot RAISES rather than vanishing —
#: the opposite of `data:`, where `extra="ignore"` silently ate one (#550).
_VAL_SUBBLOCK = ConfigDict(extra="forbid", frozen=True)


class HallucinationTestConfig(BaseModel):
    """Hallucination test: insert N features into the target and score how many survive.

    Only diffusion validation with an acceleration cascade computes it; the audit
    (``hallucination_test_has_a_reader``) rejects an enabled one anywhere else.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=False)
    method: Literal["feature_insertion", "lesion_swap", "edge_jitter"] = Field(
        default="feature_insertion"
    )
    n_features: int = Field(default=5, ge=1)
    interval_validations: int = Field(default=4, ge=1)


class ValidationScheduleConfigSchema(BaseModel):
    """*How often* validation runs.

    Four spellings arrived here for one cadence. ``eval_interval`` and
    ``frequency_steps`` are the same number with the same default (1000): 58
    arms declare both and **not one of them disagrees**, which is what makes
    merging them safe rather than a guess. Only ``eval_interval`` was ever read
    (`pipelines/training_loop.py`), so the merge also turns 58 arms' dead
    ``frequency_steps`` into a knob that finally reaches the loop.

    ``on_epoch`` and ``interval_epochs`` are NOT duplicates and both survive:
    the first picks the epoch-based mode, the second is its N.
    """

    model_config = _VAL_SUBBLOCK

    interval_steps: int = Field(
        default=1000,
        ge=1,
        description=(
            "Run validation every N training steps (step-based mode). Must not "
            "exceed `training.max_iterations`: the loop gate is a bare "
            "`iteration % interval_steps == 0` with no first/last-iteration "
            "force, so an interval above the budget yields ZERO validation "
            "events -- early stopping never evaluates, no best checkpoint "
            "is written, and the run still exits reporting success. "
            "`_execute_training_loop` rejects that combination at startup "
            "(`ConfigurationError`) unless `on_epoch` supplies events instead. "
            "`ge=1` cannot express this: the budget is a field in another block "
            "and can be epoch-derived at runtime, so the check is a runtime "
            "guard rather than a validator. Watch it when shortening a run with "
            "`-O training.max_iterations=...` -- the override moves the "
            "budget under a fixed interval."
        ),
    )
    on_epoch: bool = Field(
        default=False,
        description=(
            "ADDITIONALLY run validation at each epoch boundary, every "
            "`interval_epochs` epochs. Additive: it does not replace "
            "`interval_steps`, so enabling it can only add validation events, "
            "never remove the one an arm selects its checkpoint from."
        ),
    )
    interval_epochs: int = Field(
        default=1,
        ge=1,
        description=(
            "Run validation every N epochs. Only consulted in epoch-based mode."
        ),
    )


class ValidationLoaderConfigSchema(BaseModel):
    """How validation batches are drawn.

    ``batch_size`` absorbs BOTH prior spellings. They were not interchangeable:
    ``effective_val_batch_size`` and `data_builder.py` preferred the short
    ``val_batch_size``, while `training_pipeline_director.py:690` read only the
    long ``validation_batch_size`` — and **74 arms declare the two with
    different values**, so which batch size a run used depended on which builder
    path it took. One field ends that by construction.

    The short form wins, matching the precedence both field descriptions
    already documented; `_resolve_batch_size_duplicate` logs whenever it
    displaces a disagreeing long form.
    """

    model_config = _VAL_SUBBLOCK

    batch_size: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Validation batch size; None inherits the training batch size. "
            "Set to 1 or 2 to prevent validation OOM when the training batch is "
            "large or validation uses 5D->4D slice flattening (see "
            "docs/superpowers/specs/2026-05-04-smoke-test-postmortem-fix-spec.md)."
        ),
    )
    chunk_size: int = Field(
        default=2,
        ge=1,
        description=(
            "Micro-batch size for chunked validation inference. Reduces peak GPU "
            "memory when validation batches are large (e.g. 18 slices from a "
            "5D->4D flatten)."
        ),
    )
    num_batches: int | None = Field(
        default=None,
        description="Number of batches to validate on (None = all), for speed.",
    )
    num_samples: int | None = Field(
        default=None,
        description="Number of validation samples (None = all).",
    )
    num_workers: int = Field(
        default=1,
        ge=0,
        description=(
            "Loader threads of the VALIDATION loader; training keeps its own "
            "`data.loader.num_workers`. The default 1 decodes the next batches in the "
            "background while the current one is scored, without the GIL. Each "
            "further thread can hold one more decoded volume (whole volumes run to "
            "~226 MB), so raise it with the job's memory in mind. 0 decodes on the training thread, which "
            "leaves the GPU idle for the length of every read."
        ),
    )
    shuffle: bool = Field(
        default=False,
        description="Randomly shuffle validation data during evaluation.",
    )
    shard_across_ranks: bool = Field(
        default=True,
        description=(
            "Under data-parallel training, split the validation set across ranks "
            "(each rank scores 1/N of it). False keeps it whole: every rank scores "
            "the same batches a single-GPU run would, so a multi-GPU arm is selected "
            "on the same slices as its single-GPU siblings, at single-GPU validation "
            "cost. The per-R cascading CSV is written from rank 0 only, so with "
            "sharding it covers rank 0's share. Refused under FSDP and ZeRO-3, whose "
            "forward is a collective: declare false there."
        ),
    )
    device_prefetch: int = Field(
        default=DEFAULT_DEVICE_PREFETCH,
        description=(
            "Validation (and infer) batches whose host-to-device copy is issued ahead of the "
            "scoring step on a side CUDA stream (default 2); device memory grows by that many "
            "batches. 0 copies each batch on the compute stream as it is drawn. Left unset on "
            "a CPU or other non-CUDA device it resolves to 0 and is logged; a value > 0 set "
            "there raises."
        ),
    )

    @field_validator("device_prefetch", mode="before")
    @classmethod
    def _check_device_prefetch(cls, value: object) -> int:
        return validate_device_prefetch(value)


class RecorruptedInferenceConfigSchema(BaseModel):
    """``validation.scoring.recorrupted_inference``: the R2R Monte-Carlo estimator (#2329).

    An R2R-trained network denoises a *recorrupted* input, so it is scored on the
    average of its outputs over ``samples`` fresh recorruptions of the
    validation input rather than on the raw repetition (``PAPER.md`` Theorem 4).
    Read by ``ModelValidationMixin.validation_step`` through
    ``mixins/recorrupted_inference.py``, which refuses it on any
    ``data.target_mode`` other than ``r2r``/``nullspace_r2r``.
    """

    model_config = _VAL_SUBBLOCK

    samples: int = Field(
        ge=1,
        description=(
            "J, the recorruptions averaged per validation input; each is one forward, "
            "run sequentially. Generalized R2R uses 5 for Gaussian noise."
        ),
    )
    alpha: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "target_mode 'r2r' only: the draw strength tau. None uses data.r2r_alpha, "
            "the strength the network was trained at."
        ),
    )
    angle_deg: float | None = Field(
        default=None,
        gt=0.0,
        lt=90.0,
        description=(
            "target_mode 'nullspace_r2r' only: the split angle, tau = tan(angle). None "
            "uses data.r2r_split_angle_deg, the angle the network was trained at."
        ),
    )

    @model_validator(mode="after")
    def _one_strength(self) -> "RecorruptedInferenceConfigSchema":
        if self.alpha is not None and self.angle_deg is not None:
            raise ValueError(
                "recorrupted_inference takes alpha (r2r) or angle_deg (nullspace_r2r), "
                "never both: one of them would be unread."
            )
        return self


class DivergenceProjectionConfigSchema(BaseModel):
    """``validation.scoring.divergence_projection``: score the velocity volume after a soft Leray projection.

    Read by ``PhaseContrastReconStrategy``, which hands each assembled subject volume to
    ``infrastructure/physics/leray_projection.py`` and publishes the volume metrics of the
    projected field beside the primary ones under a ``_div_projected`` suffix. Training and
    the primary numbers are unchanged.
    """

    model_config = _VAL_SUBBLOCK

    weight_mm2: float = Field(
        gt=0.0,
        description=(
            "lambda in `argmin lambda*||div v||^2 + ||v - v0||^2`, in mm^2 (the divergence is "
            "per mm). Small keeps the measured field; larger approaches the exact Leray projection at O(sqrt(weight)) solver steps, and a weight needing more than 2000 steps raises."
        ),
    )


class TestTimeOptimizationConfigSchema(BaseModel):
    """``validation.scoring.test_time_optimization``: refine the model's tissue maps, then score.

    Read by ``ModelValidationMixin`` through ``mixins/test_time_refinement.py``: the network runs
    once, its log-space maps take ``steps`` plain-SGD steps on ``weight * data term + anchor`` and
    the image they render is scored. Scoring time only; ``infer`` refuses it (the estimator needs
    the validation batch's measurement). Mutually exclusive with ``recorrupted_inference``.
    """

    __test__ = False

    model_config = _VAL_SUBBLOCK

    objective: Literal["bloch_signal"] = Field(
        description=(
            "Registered tto objective (`infrastructure/optimization/tto/objectives.py`); "
            "`bloch_signal` is Bloch-parametrised soft data consistency on a model that "
            "exposes rho/T1/T2."
        ),
    )
    weight: float = Field(
        gt=0.0,
        description=(
            "lambda: the data term's weight against the anchor to the network's maps. Plain "
            "gradient descent diverges when weight * learning_rate is large (weight 5 at 0.05 "
            "on the synthetic scene); val_tto_objective_ratio above 1 shows it."
        ),
    )
    steps: int = Field(ge=1, le=1000, description="Plain-SGD steps per validation batch.")
    learning_rate: float = Field(
        default=1e-2, gt=0.0, description="SGD step, in log units of the maps (per-pixel scaling)."
    )


class DownstreamSegmentationConfigSchema(BaseModel):
    """A trained segmenter that scores predictions; absent means off, there is no default model."""

    model_config = _VAL_SUBBLOCK

    checkpoint: str = Field(description="Checkpoint of a SegmentationStrategy run.")
    config: str | None = Field(
        None, description="Its training YAML, when no resolved_config.json sits beside it."
    )


class ValidationScoringConfigSchema(BaseModel):
    """*What* validation measures.

    The block is ``scoring``, not ``metrics``, and that is load-bearing rather
    than taste. The retired scalar is ``validation.metrics``, and the fold
    matches on the key alone — so a block named ``metrics`` would make the key
    mean both the old scalar and its own destination. A legacy-only arm would
    then break on declaration order, and a MIGRATED arm writing
    ``metrics: {compute: [...]}`` would have that block folded into itself.
    ``TestNoLegacyLeafNamesADestinationBlock`` pins the rule.

    The list leaf is ``compute`` for a plainer reason: it is the spelling the
    standing ``metrics.compute_*`` -> ``metrics.compute: [psnr, ssim]``
    migration already uses, so the two surfaces read the same way.
    """

    model_config = _VAL_SUBBLOCK

    compute: list[str] | dict[str, bool] | None = Field(
        default=None,
        description=(
            "Metrics to compute during validation; None inherits "
            "`training.metrics`. An empty list, or one naming only keys the "
            "strategy emits itself, computes no registry metric. A list of "
            "registry names — ['psnr', 'ssim', 'lpips'] — is the only shape "
            "any arm uses; the dict form "
            "{'psnr': True} is accepted for back compatibility."
        ),
    )
    @field_validator("compute", mode="after")
    @classmethod
    def _dict_form_selects_only_true(
        cls, value: list[str] | dict[str, bool] | None
    ) -> list[str] | None:
        # Every reader takes a name list; a {name: False} entry must not survive as a key.
        if isinstance(value, dict):
            return [name for name, on in value.items() if on]
        return value

    primary: str = Field(
        default="psnr",
        description="Primary metric for early stopping and model selection.",
    )
    domain: str | None = Field(
        default=None,
        description=(
            "Domain for validation metrics: 'image', 'kspace', or None to "
            "auto-detect from the physics config / inherit `training.metrics.domain`."
        ),
    )
    output_transform: str | None = Field(
        default=None,
        description=(
            "Transform applied before validation metrics: 'ifft_magnitude' (RSS "
            "image), 'ifft_target_magnitude', 'ifft_sense_adjoint', 'magnitude', "
            "'sense_magnitude' (|S^H F^H y| with the validation batch's normalised "
            "coil maps; raises when the batch carries none), "
            "'sense_weighted_magnitude' (the same without the division by the coil "
            "weighting, for maps that fade at the edge of the head), or None. One "
            "transform per block: the SENSE image metrics beside an RSS pair are "
            "the `sense_psnr`/`sense_ssim` entries of `compute`. Any other name RAISES "
            "— 'fft' and 'ifft_mag_combine' were advertised here and dispatched "
            "by nothing. This is the knob the VALIDATION path reads; "
            "`metrics.transform` is read by the training-metrics path only. "
            "SSOT: infrastructure/training/utils/metric_transform.py."
        ),
    )
    enable_image_metrics: bool = Field(
        default=True,
        description=(
            "Compute image-quality metrics (PSNR, SSIM, MAE) in addition to the validation loss."
        ),
    )
    coil_manifold_projection: bool = Field(
        default=False,
        description=(
            "Project a multi-coil k-space prediction onto the per-pixel coil manifold "
            "(s_hat s_hat^H from the batch's complex coil maps) before the image metrics "
            "and val_loss. ||Pf - x|| <= ||f - x|| for any rank-one truth, so it never "
            "increases error. Raises when the batch carries no complex maps (declare "
            "`espirit_sensitivity`) or the model does not output k-space. The null-space "
            "certificate (null_space_residual, _fraction) still reads the unprojected "
            "output; every other metric, the repetition-based decomposition included, "
            "grades the projected one, with pred_alt projected the same way. Read by "
            "ModelValidationMixin.validation_step."
        ),
    )
    coil_support_metrics: bool = Field(
        default=False,
        description=(
            "Also score mse, nmse, psnr and ssim (those the arm computes) inside the support of the "
            "batch's coil maps, as `val_support_<m>`, and the zero-filled input as "
            "`val_zf_support_<m>`. The support is `coil_support` of the maps and reads no model "
            "output. Raises without coil maps or a data range. Read by ModelValidationMixin."
        ),
    )
    measurement_maps: Literal["off", "metrics"] = Field(
        default="off",
        description=(
            "kspace_cold_diffusion validation calibrates coil maps from the fully "
            "sampled reference, so every SENSE-combined metric is oracle-assisted at "
            "high R. 'metrics' re-scores the same prediction with maps calibrated "
            "from the rung's masked measurement alone (the predict estimator) and "
            "publishes them beside the oracle numbers as `val_<m>_measmaps`, "
            "`val_zf_<m>_measmaps` and `val_hfen_measmaps_vs_zf_mean`; the "
            "prediction itself stays conditioned on the oracle maps. 'off' "
            "publishes nothing extra. Raises at strategy construction on a model "
            "that takes no coil maps. Read by DiffusionTrainingStrategy."
        ),
    )
    test_time_optimization: TestTimeOptimizationConfigSchema | None = Field(
        default=None,
        description=(
            "bloch_parameter_bottleneck arms with data.coils.keep_measurement: refine the "
            "predicted tissue maps by the declared objective before scoring (T1w slices are "
            "skipped and counted). Scoring time only; refused by infer and by any other "
            "scoring estimator declared beside it."
        ),
    )
    divergence_projection: DivergenceProjectionConfigSchema | None = Field(
        default=None,
        description=(
            "phase_contrast_recon only: also score each subject's velocity volume after the "
            "closed-form soft Leray projection (`_div_projected` metrics). Refused on any "
            "other strategy and on an encoding scheme with fewer than three directions."
        ),
    )
    recorrupted_inference: RecorruptedInferenceConfigSchema | None = Field(
        default=None,
        description=(
            "R2R arms only: score the mean of the model over `samples` fresh "
            "recorruptions of each validation input, the estimator the R2R objective "
            "defines, instead of the model on the raw repetition. `pred_alt` is formed "
            "the same way, and the average is taken before coil_manifold_projection."
        ),
    )
    downstream_segmentation: DownstreamSegmentationConfigSchema | None = Field(
        None,
        description="Adds val_downstream_segmentation_dice (test pass included): foreground "
        "Dice of the segmenter on the prediction against the segmenter on the target.",
    )
    change_probe: ChangeProbeConfigSchema | None = Field(
        default=None,
        description=(
            "Inject a known change into the second repetition of each validation slice and "
            "score how small a change the arm can show (the `change_*` and `pair_*` metrics). "
            "Needs data.emit_alternate_input and data.emit_heldout_repetitions."
        ),
    )

    @model_validator(mode="after")
    def _one_scoring_estimator(self) -> "ValidationScoringConfigSchema":
        if self.test_time_optimization is not None and self.recorrupted_inference is not None:
            raise ValueError(
                "validation.scoring.test_time_optimization and recorrupted_inference are two "
                "scoring estimators; declare one."
            )
        return self


class ValidationVisualizationConfigSchema(BaseModel):
    """Validation image dumps.

    Only the gate and its cadence live here. ``num_visualizations`` and
    ``visualization_dir`` were never read and are refused at load (#563).
    """

    model_config = _VAL_SUBBLOCK

    enabled: bool = Field(
        default=False,
        description="Save validation visualizations.",
    )
    interval: int = Field(
        default=1000,
        ge=1,
        description="Save visualizations every N steps.",
    )


class ValidationSamplingConfigSchema(BaseModel):
    """Reverse-diffusion sampling *at validation time*, where it differs from training."""

    model_config = _VAL_SUBBLOCK

    steps: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Reverse-diffusion steps used at validation. Set equal to the "
            "deployment sampler steps so the validation curve reflects "
            "deployment-time performance (plan §15 / A5.6). None falls back to "
            "`training.diffusion.sampling_steps`."
        ),
    )
    enable_multistep_cold: bool = Field(
        default=False,
        description=(
            "Cold-diffusion validation/inference: reconstruct via the genuine "
            "multi-step reverse restoration (the registered `cold_mri` sampler / "
            "`PhysicsInformedColdDiffusion.sample`: x_T=measurement -> ... -> "
            "x_0, enforcing data consistency every step) instead of a single "
            "deterministic forward pass. The single forward is a one-shot x0 "
            "regressor that converges to the posterior mean (blur/blank) at heavy "
            "undersampling; iterative sampling builds structure progressively. "
            "WARNING (pitfall #18): this changes what the validation metric "
            "MEASURES, so early-stopping/best-metric thresholds must be "
            "re-baselined, and it is ~steps x slower. Only the "
            "`kspace_cold_diffusion` cold branch honours it."
        ),
    )
    ensemble_samples: int = Field(
        default=1,
        ge=1,
        le=4,
        description=(
            "Stochastic cold-diffusion reverse samples drawn per validation input "
            "when `enable_multistep_cold` is on. 1 (default) is the single "
            "reconstruction every arm validated with before this knob. N > 1 runs "
            "the multi-step sampler N times with distinct C6 noise streams (seed "
            "offsets 0..N-1 on the sampler_seed), grades the pixelwise mean, and "
            "emits `val_ensemble_std_mean` and `val_empirical_coverage` per rung. "
            "Needs `model.model_kwargs.sampler_sigma > 0`: at sigma 0 every member "
            "is identical and the load is refused. Capped at 4 because validation "
            "costs N x the multistep pass, per rung."
        ),
    )
    coverage_k: float = Field(
        default=2.0,
        gt=0,
        description=(
            "Half-width, in ensemble standard deviations, of the per-pixel "
            "interval `mean +/- k * std` that `val_empirical_coverage` counts "
            "target pixels inside. Read only when `ensemble_samples > 1`."
        ),
    )

    residual: ResidualSamplingConfigSchema = Field(
        default_factory=ResidualSamplingConfigSchema,
        description=(
            "Stage A null-space residual sampler (`residual_sampling.py`). Under a mode other "
            "than `none` the ensemble members are `mu + r_i` around ONE sampler call, and "
            "`ensemble_samples` must be 2 to 4."
        ),
    )

    sweep: SamplerSweepConfigSchema | None = Field(
        default=None,
        description=(
            "Score the held-out test pass once more per grid value of one sampler argument "
            "(`axis: nfe | cfg`, `values: [...]`), on the same weights, after the headline "
            "pass, which stays unchanged. Each point writes `test/sweep/<axis>_<value>/` and "
            "one row of `sampler_sweep.json` beside `final_eval.json`; the report draws "
            "`psnr_vs_nfe` / `psnr_vs_cfg` from it. Refused at launch where the sampler cannot "
            "take the argument (`sampler_sweep_admission`)."
        ),
    )

    reveal_attribution: bool = Field(
        default=False,
        description=(
            "Attribute the reconstruction error to the reverse step that wrote "
            "each coefficient, and emit one `val_band_*` column per reveal band "
            "(`models/diffusion/reveal_attribution.py`). The freeze loops write "
            "every unobserved coefficient exactly once, so the final k-space "
            "partitions by writing step; each band reports its complex gain, "
            "whose MODULUS is amplitude shrinkage and whose ARGUMENT is the "
            "systematic phase error that displaces the band along the "
            "phase-encode axis. An ORACLE diagnostic -- it reads the target, so "
            "it measures and never steers. Needs `enable_multistep_cold` (a "
            "single forward has no reveal schedule to partition by) and a "
            "line-structured mask; a point pattern or non-Cartesian trajectory "
            "RAISES rather than reporting a band that is not one."
        ),
    )

    reverse_step_telemetry: bool = Field(
        default=False,
        description=(
            "Emit the per-step, per-ring reverse telemetry of the bounded reverse "
            "loops (`models/diffusion/reverse_step_telemetry.py`): "
            "`val_rev_s{i:02d}_{env|clip}_bind_{ring}`, the share of each ring the "
            "decay envelope and the magnitude clamp lowered at the i-th model call, "
            "and under `replace_freeze_dc_t0` `val_rev_s{i:02d}_regret_{ring}`, "
            "sum |x0_T - x_frozen|^2 over the bins frozen at that call. "
            "`val_reverse_envelope_bind_fraction` is emitted whatever this says. "
            "Needs `enable_multistep_cold`."
        ),
    )

    @model_validator(mode="after")
    def _step_telemetry_needs_the_multistep_sampler(self) -> "ValidationSamplingConfigSchema":
        """Per-step columns exist only under the multi-step cold sampler; refused at load otherwise."""
        if self.reverse_step_telemetry and not self.enable_multistep_cold:
            raise ValueError(
                "validation.sampling.reverse_step_telemetry reports the reverse loop "
                "step by step, which exists only under the multi-step cold sampler: "
                "set enable_multistep_cold: true, or leave reverse_step_telemetry at false."
            )
        return self

    @model_validator(mode="after")
    def _reveal_attribution_needs_the_multistep_sampler(self) -> "ValidationSamplingConfigSchema":
        """The partition is over reveal steps, which a single forward does not have.

        Refused at load rather than emitting empty columns: an all-``nan``
        `val_band_*` block reads as "the bands are unmeasurable", not as "the
        arm asked for a diagnostic that cannot apply to it".
        """
        if self.reveal_attribution and not self.enable_multistep_cold:
            raise ValueError(
                "validation.sampling.reveal_attribution partitions the reconstruction "
                "by the reverse step that wrote each coefficient, which exists only "
                "under the multi-step cold sampler: set enable_multistep_cold: true, "
                "or leave reveal_attribution at false."
            )
        return self

    @model_validator(mode="after")
    def _ensemble_needs_the_multistep_sampler(self) -> "ValidationSamplingConfigSchema":
        """N > 1 without the multi-step sampler would be N identical forwards.

        Only `PhysicsInformedColdDiffusion.sample` carries the C6 noise stream;
        the single-step forward is deterministic, so an ensemble on it is a
        facade. Refused at load rather than silently reported as std 0.
        """
        if self.residual.mode != "none" and self.ensemble_samples < 2:
            raise ValueError(
                f"validation.sampling.residual.mode={self.residual.mode!r} draws "
                f"ensemble_samples members around the mean; ensemble_samples="
                f"{self.ensemble_samples} draws none to judge. Set it to 2-4."
            )
        if self.ensemble_samples > 1 and not self.enable_multistep_cold:
            raise ValueError(
                f"validation.sampling.ensemble_samples={self.ensemble_samples} draws "
                "stochastic reverse samples, which only the multi-step cold sampler "
                "produces: set enable_multistep_cold: true, or leave ensemble_samples at 1."
            )
        return self


class ValidationGatesConfigSchema(BaseModel):
    """Degeneracy and defensibility gates — the checks that can FAIL a run.

    Distinct from `metrics`, which only measures: each of these exists to catch
    a specific way a run can score well while meaning nothing (pitfalls #16/#20).
    """

    model_config = _VAL_SUBBLOCK

    input_dependence_tol: float | None = Field(
        default=None,
        gt=0,
        description=(
            "L4 measurement-independence gate. During cascaded validation the "
            "strategy measures the spread of the prediction across the "
            "acceleration cascade (per-pixel structural std, or the per-level "
            "val_pred_mean_<R>x scalars as a fallback) via the "
            "`input_dependence_spread` metric. When that spread falls below this "
            "tolerance the run is flagged as collapsed "
            "(`val_measurement_collapse=1.0` + a warning the strict smoke audit "
            "catches), pinpointing the Experiment-11 'DC blob' where the output "
            "is a measurement-independent constant. None disables the gate; a "
            "positive float enables it (e.g. 0.01)."
        ),
    )
    input_fingerprint: Literal["enforce", "record"] = Field(
        default="enforce",
        description=(
            "Each cascading-validation rung stamps an exact checksum of the masked "
            "input and mask it scored (``input_fingerprint`` in the cascading CSV). "
            "``enforce`` raises when a pass scores a different input than the last "
            "pass the run's CSV recorded, which is how a resume that silently changed "
            "the validation set shows up; ``record`` logs the change and continues, "
            "for a deliberate change of validation data or masks."
        ),
    )
    held_out_severity_eval: bool = Field(
        default=False,
        description=(
            "Evaluate at the held_out_severity_grid points in addition to standard "
            "in-distribution validation. Cold-diffusion paradigm pitfall guard "
            "(plan §12 / A5.8)."
        ),
    )
    held_out_severity_grid: list[float] | None = Field(
        default=None,
        description=(
            "Out-of-training-range severities for held_out_severity_eval: multipliers (> 1) "
            "of the strategy's training severity, e.g. motion-meta's training.motion. A "
            "diffusion arm declares held_out_accelerations instead. Read only with "
            "held_out_severity_eval: true."
        ),
    )
    held_out_accelerations: list[float] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Held-out acceleration rungs a diffusion arm scores beyond its cascade, written "
            "as val_<m>_heldout_<R>x. Finite, strictly increasing, each above "
            "undersampling.base_acceleration and off validation.cascade.levels. Read only "
            "with held_out_severity_eval: true."
        ),
    )
    held_out_severity_axes: list[TwinSeverityAxis] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Simulator axes a held-out severity level scales jointly (every axis by the "
            "same grid point). None scales motion, B0 and B1 where the strategy's "
            "simulator reads them; a declared axis the simulator does not read is refused."
        ),
    )

    held_out_twin: HeldOutTwinConfigSchema | None = Field(
        default=None,
        description=(
            "A degradation-only digital twin applied to the loaded validation input and the "
            "levels it is scored at (val_<m>_valtwin_x<s>), for strategies whose validation "
            "scores the loaded input. Read only with held_out_severity_eval: true, and "
            "never beside a held_out_severity_grid."
        ),
    )

    @field_validator("held_out_accelerations")
    @classmethod
    def _accelerations_are_finite_and_ascending(
        cls, rungs: list[float] | None
    ) -> list[float] | None:
        if rungs is None:
            return None
        bad = [r for r in rungs if not (math.isfinite(r) and r > 0)]
        if bad:
            raise ValueError(f"held_out_accelerations {bad} are not finite and positive")
        if any(b <= a for a, b in pairwise(rungs)):
            raise ValueError(f"held_out_accelerations {rungs} are not strictly increasing")
        return rungs

    @model_validator(mode="after")
    def _held_out_switch_matches_its_levels(self) -> "ValidationGatesConfigSchema":
        declared = [
            key
            for key, value in (
                ("held_out_severity_grid", self.held_out_severity_grid),
                ("held_out_accelerations", self.held_out_accelerations),
                ("held_out_twin", self.held_out_twin),
            )
            if value is not None
        ]
        if declared and not self.held_out_severity_eval:
            raise ValueError(
                f"validation.gates.{' and '.join(declared)} is read only with "
                "held_out_severity_eval: true; turn the gate on or remove the levels."
            )
        if self.held_out_severity_eval and not (
            self.held_out_severity_grid
            or self.held_out_accelerations
            or self.held_out_twin is not None
        ):
            raise ValueError(
                "validation.gates.held_out_severity_eval is true but declares no levels; "
                "declare a held_out_severity_grid, held_out_accelerations or a held_out_twin, "
                "or turn the gate off."
            )
        return self

    @model_validator(mode="after")
    def _severity_axes_need_a_grid(self) -> "ValidationGatesConfigSchema":
        if self.held_out_severity_axes is not None and not (
            self.held_out_severity_eval and self.held_out_severity_grid
        ):
            raise ValueError(
                "validation.gates.held_out_severity_axes is read only with "
                "held_out_severity_eval: true and a held_out_severity_grid; declare both or "
                "remove the axes."
            )
        return self
    hallucination_test: HallucinationTestConfig = Field(
        default_factory=HallucinationTestConfig,
        description=(
            "Hallucination test sweep — clinical-defensibility hook "
            "(plan §13 / A5.9). Disabled by default."
        ),
    )


class ValidationSelectionConfigSchema(BaseModel):
    """Checkpoint selection on the cascade's ring fidelity, with fabrication guards.

    ``rule: none`` (the default) emits nothing and changes no column. ``guarded_ring_fidelity``
    scores ``val_guarded_ring_fidelity_mean``: the mean over mid1/mid2 of the ring NRMSE
    relative to zero-fill, plus ``penalty`` times the guard excess summed over
    ``guard_accelerations`` (8x by default). ``guarded_hfen_vs_zf`` adds the same penalty to
    the cohort's ``val_hfen_vs_zf_mean`` instead. Thresholds
    were read from the kspace_filling M4Raw loss_v2 cohort (18 arms, last iteration, 8x):
    fabrication_excess median 0.270, range 0.247 to 0.313; nse_hall median 0.835, range 0.791
    to 0.860. The defaults sit above that median, so a typical arm passes and the two highest
    fabrication arms trip. The ring power-ratio guard defaults to 1.05, the value the analysis
    plan names.
    """

    model_config = _VAL_SUBBLOCK

    rule: SelectionRule = Field(
        default=SelectionRule.NONE,
        description=(
            "Selection rule: 'none' (no extra metric), 'guarded_ring_fidelity', or "
            "'guarded_hfen_vs_zf' (the cohort's val_hfen_vs_zf_mean plus the guard penalty, "
            "emitted as val_guarded_hfen_vs_zf_mean). Read by DiffusionTrainingStrategy, which "
            "stamps the composite after the cascade mean; an arm that selects on it names the "
            "composite in early_stopping.metric."
        ),
    )
    guard_accelerations: list[float] = Field(
        default_factory=lambda: [8.0],
        description=(
            "Cascade rungs at which the fabrication, nse_hall and ring-power guards are "
            "evaluated; the excess is summed over rungs and each rung's excess is stamped as "
            "val_selection_guard_excess_<R>x. Every rung must be one the cascade validates "
            "(audit: selection_rule_metrics_declared). Default [8] is the original 8x-only guard."
        ),
    )
    # Set in #3340 (2026-10-27) on 18 kspace_filling arms at 8x; predates acquirable-only bins.
    fabrication_max: float = Field(
        default=0.30,
        gt=0,
        description="Guard: fabrication_excess at 8x above this adds penalty x excess.",
    )
    nse_hall_max: float = Field(
        default=0.88,
        gt=0,
        description="Guard: nse_hall at 8x above this adds penalty x excess.",
    )
    power_ratio_max: float = Field(
        default=1.05,
        gt=0,
        description=(
            "Guard: a ring whose target SNR at 8x is at least 4 must have a prediction/target "
            "power ratio at or below this."
        ),
    )
    penalty: float = Field(
        default=10.0,
        ge=0,
        description="Weight on the summed guard excess in the composite.",
    )

    @field_validator("guard_accelerations", mode="before")
    @classmethod
    def _guard_rungs_are_a_ladder(cls, value: Any) -> list[float]:
        """Same legality rule as ``validation.cascade.levels``; an empty list is refused."""
        from spectramr.core.cascading_validation import normalize_cascade_levels

        if not value:
            raise ValueError("validation.selection.guard_accelerations needs at least one rung")
        return [float(level) for level in normalize_cascade_levels(value)]


class ValidationCascadeConfigSchema(BaseModel):
    """Which acceleration rungs the validation cascade evaluates.

    The ladder used to be a module constant read straight out of
    ``core.cascading_validation`` by the strategy — so an arm could set
    ``undersampling.acceleration_range`` freely for *training* while
    *validation* stayed pinned at 2/8/32 with no way to say otherwise. Training
    already draws its severities from config; this is the same knob for the
    other side of the loop.
    """

    model_config = _VAL_SUBBLOCK

    levels: list[float] | None = Field(
        default=None,
        description=(
            "In-distribution acceleration rungs for the cascading validation "
            "sweep, e.g. [2, 4, 8]. Each rung is evaluated in its own pass and "
            "written as one row of validation_metrics.csv (columns "
            "`acceleration_level` / `timestep`) plus the flat "
            "`val_<metric>_<R>x` names the L4 gate indexes by. Omit the key — "
            "or leave it null — for the default ladder (2, 8, 32), which is "
            "what every arm evaluated before this knob existed. Values are "
            "deduplicated and sorted ascending; the first rung must be the "
            "mildest because the accel-gap readout subtracts the last from the "
            "first. Under `undersampling.schedule_type: step` a rung that is "
            "not in `undersampling.acceleration_range` cannot be inverted to a "
            "timestep and is SKIPPED at runtime — `spectramr audit` warns about "
            "that before the launch (`validation_cascade_levels_in_range`)."
        ),
    )

    @field_validator("levels", mode="before")
    @classmethod
    def _reject_bool_levels(cls, value: Any) -> Any:
        """Refuse a boolean rung BEFORE Pydantic coerces it to a number.

        ``bool`` is a subclass of ``int``, so a ``list[float]`` field turns
        ``levels: [true]`` into ``[1.0]`` — a perfectly legal ladder that
        nobody asked for, evaluated and reported as though it were declared.
        That is the silent substitution non-negotiable 3 forbids, and it is
        also the one case where this field and
        ``normalize_cascade_levels`` (which rejects bools) would otherwise
        disagree about the same input. Numeric strings are still coerced, as
        on every sibling float field — the divergence being closed here is the
        one that changes the *value*, not the one that changes the spelling.
        """
        if isinstance(value, list) and any(isinstance(v, bool) for v in value):
            raise ValueError(
                "validation.cascade.levels contains a boolean. Accelerations "
                "are numbers; `true` would silently become R=1.0."
            )
        return value

    @field_validator("levels")
    @classmethod
    def _validate_levels(cls, value: list[float] | None) -> list[float] | None:
        """Reject an illegal ladder at load time, via the ONE owner of the rule.

        The check lives in ``core.cascading_validation.normalize_cascade_levels``
        and is merely *called* here (non-negotiable 17) — re-implementing "is
        this ladder legal" beside the runtime resolver is how the two come to
        disagree, and a disagreeing validator admits a ladder the strategy then
        silently reinterprets. Imported inside the function because every other
        ``config/`` → ``core/`` edge in this package is lazy for the same
        reason: schemas are imported early enough that a module-level edge
        risks a cycle.
        """
        if value is None:
            return None
        from spectramr.core.cascading_validation import normalize_cascade_levels

        return [float(level) for level in normalize_cascade_levels(value)]


def forward_is_collective(strategy: str, zero_stage: int | None) -> bool:
    """``True`` when the forward pass all-gathers parameters across ranks (FSDP, ZeRO-3)."""
    return strategy == "fsdp" or (strategy == "deepspeed" and zero_stage == 3)


def refuse_sharded_validation(
    strategy: str, zero_stage: int | None, shard_across_ranks: bool
) -> None:
    """Raise when validation is sharded under a collective forward.

    A rank with fewer validation batches would leave the loop while its peers still
    run the forward's all-gathers, and the job would hang. Shared by the config
    validator and the strategies' build path, so both refuse the same runs.
    """
    if shard_across_ranks and forward_is_collective(strategy, zero_stage):
        raise ValueError(
            f"validation.loader.shard_across_ranks: true under parallel.strategy={strategy!r}"
            f"{'' if zero_stage is None else f' (zero_stage={zero_stage})'}: its forward "
            "gathers parameters across ranks, so ranks must run the same validation batches. "
            "Set validation.loader.shard_across_ranks: false."
        )


def validation_declared_off(validation: Any) -> bool:
    """``True`` when the arm declares ``validation.enabled: false``; the flag's one reader.

    An absent block and the default both mean validation is on, so only an explicit ``False``
    turns it off. The data builder consults this to attach no val loader and the training
    loop to stay silent about the loader it therefore does not find (issue #673).
    """
    return validation is not None and getattr(validation, "enabled", True) is False


class ValidationConfigSchema(BaseModel):
    """Validation dataset and evaluation configuration.

    Reads in the order a reader asks: *how often* (`schedule`), *on what*
    (`loader`), *measuring what* (`metrics`), *failing on what* (`gates`), plus
    `visualization` and diffusion-only `sampling`.

    Example:
        >>> config = ValidationConfigSchema(
        ...     enabled=True,
        ...     schedule={"interval_steps": 1000},
        ... )

    The flat spellings are refused and gone from Python, so there is one read
    path and one accepted spelling in YAML.

    `enabled` stays flat and is read through `validation_declared_off` (issue #673).

    `split` is **read by nothing** and stays flat so that it does not look wired: the
    live validation fraction is `data.split.validation_fraction` (issue #673). The other
    flat scalars are live and belong to no group here.
    """

    model_config = {
        "protected_namespaces": (),
        "extra": "forbid",
        "frozen": True,
    }

    # ---- phase 10: grouped sub-blocks ------------------------------------
    schedule: ValidationScheduleConfigSchema = Field(default_factory=ValidationScheduleConfigSchema)
    loader: ValidationLoaderConfigSchema = Field(default_factory=ValidationLoaderConfigSchema)
    scoring: ValidationScoringConfigSchema = Field(default_factory=ValidationScoringConfigSchema)
    visualization: ValidationVisualizationConfigSchema = Field(
        default_factory=ValidationVisualizationConfigSchema
    )
    sampling: ValidationSamplingConfigSchema = Field(default_factory=ValidationSamplingConfigSchema)
    gates: ValidationGatesConfigSchema = Field(default_factory=ValidationGatesConfigSchema)
    cascade: ValidationCascadeConfigSchema = Field(default_factory=ValidationCascadeConfigSchema)
    selection: ValidationSelectionConfigSchema = Field(
        default_factory=ValidationSelectionConfigSchema
    )

    __folded_input_keys__ = folded_input_keys("validation")
    __folded_input_paths__ = folded_input_paths("validation")

    # Retired flat spellings: `reject_renamed_keys` raises on each, naming its canonical path.
    #
    # The reject half is not optional here even while the raise set is small.
    # This block is `extra="ignore"`, so a raise-posture record with nothing
    # to refuse it is not "retired" -- it is SILENTLY DROPPED, which the
    # renames module docstring calls strictly worse than leaving the fold in
    # place: the key stops working AND stops being visible. Promoting a
    # drained record in a block without this validator converts a working
    # fold into exactly that.
    # mypy cannot match a classmethod-wrapped factory to pydantic's validator
    # protocols; the runtime binding is the one every schema block uses.
    _reject_renamed = model_validator(mode="before")(classmethod(reject_renamed_keys("validation")))  # type: ignore[arg-type]
    # ---- ungrouped scalars ------------------------------------------------
    enabled: bool = Field(
        default=True,
        description=(
            "Enable validation during training. When false the data builder attaches no "
            "val loader, so no validation event runs, no best checkpoint is written and "
            "the validation-reachability gate does not apply; the val dataset is still "
            "instantiated with the train one (issue #673, first half). Every reader goes "
            "through validation_declared_off()."
        ),
    )
    split: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description=(
            "Fraction of training data to use for validation. NOT READ — the "
            "live knob is `data.split.validation_fraction` (issue #673)."
        ),
    )
    empty_cache_before_validation: bool = Field(
        default=True,
        description=(
            "Call torch.cuda.empty_cache() before each validation pass to free "
            "the training allocator pool (training usually holds most of VRAM; "
            "the EMA weight-swap transiently doubles parameter memory). Default "
            "True preserves the OOM-safe behavior. Set False on memory-headroom "
            "runs to avoid the allocator re-grow cost on the next train step "
            "(backlog_wasted_compute_audit_2026_05_29 PIPE-2)."
        ),
    )
    per_batch_rows: bool = Field(
        default=False,
        description=(
            "Write one row per validation slice to logs/validation_batches.csv "
            "beside validation_metrics.csv, carrying the identifiers the loader put "
            "on the batch (subject_id, contrast, slice_index, repetition_group, "
            "file_id) and the values that slice scores alone, at any "
            "validation.loader.batch_size: a batch of several slices is scored once "
            "more per slice, which is what a paired test across arms needs. A metric "
            "with no per-slice value (the training objective on a batch-wide draw, a "
            "derived column) is left empty in those rows and named in their "
            "batch_level column. A loader that serves whole volumes is scored one "
            "depth slice at a time. Metric values cross to the host once "
            "per pass, not once per batch; each rank writes its own file "
            "(validation_batches_rank<N>.csv off rank 0)."
        ),
    )
    export_kspace: bool = Field(
        default=False,
        description=(
            "Held-out test pass only (`infer --test-split`, `campaign infer`, or the end-of-"
            "training test pass): write <run>/test/kspace_export/<rung>/<file_id>.h5 per volume "
            "and scored cascade rung, holding the complex64 prediction and target k-space the "
            "metrics grade (raw coils, physical units, the model's grid before any metric crop) "
            "and the rung's mask. Costs 16*C*H*W*D + H*W*D bytes per volume per rung. Needs "
            "per_batch_rows, a k-space cold-diffusion arm and a single process; anything else "
            "raises. Training-time validation does not read it."
        ),
    )

    # Defined AFTER `_fold_renamed` so it runs BEFORE it: pydantic runs
    # `mode="before"` validators in reverse definition order. The fold would
    # otherwise see two spellings of one leaf and refuse the arm.
    @model_validator(mode="before")
    @classmethod
    def _resolve_batch_size_duplicate(cls, data: Any) -> Any:
        """Collapse the two batch-size spellings before either is folded.

        `val_batch_size` and `validation_batch_size` both mean the validation
        batch size and 74 arms declare them with DIFFERENT values, so folding
        both onto `loader.batch_size` would raise "two spellings disagree" on
        every one of them. The short form wins — the precedence the retired
        `effective_val_batch_size` property and both field descriptions already
        documented — and the displaced value is logged, not swallowed.
        """
        if not isinstance(data, dict):
            return data
        # The precedence lives in the rename SSOT (`superseded_by`), not here.
        # The migrator reads the same field, so the fixer and this validator
        # cannot drift into disagreeing about which spelling wins -- which is the
        # two-resolvers defect the whole campaign exists to remove.
        rec = RENAMES.get("validation.validation_batch_size")
        loser = rec.legacy_key if rec is not None else "validation_batch_size"
        winner = (
            rec.superseded_by.rsplit(".", 1)[-1]
            if rec is not None and rec.superseded_by
            else "val_batch_size"
        )
        if data.get(winner) is None or loser not in data:
            return data

        out = dict(data)
        displaced = out.pop(loser)
        if displaced is not None and displaced != out[winner]:
            import logging

            logging.getLogger(__name__).info(
                "[VALIDATION] val_batch_size=%r wins over validation_batch_size=%r "
                "(the short form is the documented winner); both now fold to "
                "validation.loader.batch_size",
                out[winner],
                displaced,
            )
        return out

    @model_validator(mode="after")
    def _export_kspace_names_its_slices(self) -> "ValidationConfigSchema":
        # The export assembles volumes from per-slice rows; a whole-volume batch has no slice ids.
        if self.export_kspace and not self.per_batch_rows:
            raise ValueError(
                "validation.export_kspace needs validation.per_batch_rows: true, which serves "
                "the test pass one named slice per row."
            )
        return self
