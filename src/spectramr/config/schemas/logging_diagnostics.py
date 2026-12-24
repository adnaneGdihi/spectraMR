"""``logging.diagnostics``: opt-in training diagnostics that cost extra work on sampled steps."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "EmbeddingsConfigSchema",
    "GradientConflictConfigSchema",
    "KSpaceLineSaliencyConfigSchema",
    "LoggingDiagnosticsConfigSchema",
]

_STRICT = ConfigDict(extra="forbid", frozen=True)


class GradientConflictConfigSchema(BaseModel):
    """Cosine and norm ratio between the gradients of the weighted loss terms."""

    model_config = _STRICT

    enabled: bool = Field(
        default=False,
        description=(
            "Every `logging.intervals.histogram` steps, take each weighted loss term's "
            "gradient separately (K extra backward passes on that step, never written to "
            "`.grad`) and write pairwise cosines and norm ratios to "
            "analysis/gradient_logs/gradient_conflict.csv. Runs single-process, under ddp "
            "(no static_graph, no sync_batch_norm, no multi-rank optimization.compile) "
            "and under fsdp full_shard, shard_grad_op or no_shard (no cpu_offload, compile "
            "or fp16); there every rank measures its own batch share (rank-local, no "
            "all-reduce) and rank 0 writes. deepspeed is refused at every zero_stage (its "
            "engine hooks fire on the extra backwards). Peak extra memory on a sampled step, "
            "on every rank: K full gradient sets of the scope (K x its parameter count x the "
            "parameter dtype size; under fsdp the unsharded count, not the shard), bounded by "
            "`max_terms` and `scope: module`. Under fsdp the step also re-gathers the units "
            "about K times and runs the rest of its backward without prefetch. "
            "Every other parallel configuration "
            "(gradient_conflict_admissibility.REASONS), and a strategy that does not declare `reports_loss_terms`, "
            "refuses to start."
        ),
    )
    scope: Literal["all", "module"] = Field(
        default="all",
        description="`all`: every trainable parameter of the stepped model; `module`: one submodule.",
    )
    module: str | None = Field(
        default=None,
        description="Dotted submodule path (`get_submodule`), required iff scope is `module`.",
    )
    max_terms: int = Field(
        default=8,
        ge=2,
        le=16,
        description="Refuse a step that sums more terms: memory grows as K copies of the gradients.",
    )

    @model_validator(mode="after")
    def _module_iff_scope_module(self) -> GradientConflictConfigSchema:
        if (self.scope == "module") != (self.module is not None):
            raise ValueError(
                "logging.diagnostics.gradient_conflict: `module` is required when scope is "
                f"`module` and forbidden otherwise (scope={self.scope!r}, module={self.module!r})."
            )
        return self


class EmbeddingsConfigSchema(BaseModel):
    """Pooled bottleneck features of each validated sample, for a 2-D projection."""

    model_config = _STRICT

    enabled: bool = Field(
        default=False,
        description=(
            "Hook the generator's declared bottleneck (models.interfaces.ExposesBottleneck) "
            "during validation and write each sample's spatially pooled features, its "
            "identifiers and its measured acceleration to "
            "analysis/embeddings/{split}_iter{N}.npz (and the TensorBoard projector for val). "
            "Main rank only. A model that does not declare a bottleneck, or a torch.compile'd "
            "generator, refuses to start. A row is the spatial mean (complex: magnitude, real "
            "and imaginary means) of the scored reconstruction's last bottleneck call per "
            "chunk; an ensemble keeps its last member, recorrupted inference its last draw, "
            "and under DDP only rank 0's share of the validation set is written."
        ),
    )
    every_n_passes: int = Field(
        default=1,
        ge=1,
        description="Capture every N-th validation pass (the first always); the test pass always.",
    )
    max_samples: int = Field(
        default=2048,
        ge=1,
        description="Rows kept per pass, in loader order; capture stops once reached.",
    )
    cascade_rung: float | None = Field(
        default=None,
        ge=1.0,
        description=(
            "On a cascading validation, the acceleration whose reconstruction gives the row; "
            "it must be a validation.cascade level. None: the level nearest "
            "undersampling.base_acceleration (log ratio, ties to the lower). Held-out "
            "accelerations are never used; R is measured from that rung's mask."
        ),
    )


class KSpaceLineSaliencyConfigSchema(BaseModel):
    """Drop-one / add-one error change per phase-encode line on held-out test slices."""

    model_config = _STRICT

    enabled: bool = Field(
        default=False,
        description=(
            "On the held-out test pass, for each of the first `max_slices` slices: zero each "
            "acquired phase-encode line and clear its mask bit (drop-one), or insert each "
            "unacquired line from the measurement's own acquisition and set its bit (add-one; "
            "skipped where the reference is another acquisition), reconstruct with the "
            "strategy's own validation reconstruction (coil maps held at the unperturbed "
            "batch's; a multi-step sampler runs its full reverse loop per copy at the "
            "`cascade_rung`) and score nrmse in the validation scoring frame. Writes "
            "test/kspace_line_saliency.csv and test/kspace_line_saliency_slices.csv. Lines "
            "run along data.acquisition.phase_encode_axis. Costs about "
            "(1 + ceil(L / chunk)) reconstructions per slice (each NFE model calls for a "
            "sampler), L the probed lines of the stride grid. Admitted for a single-forward "
            "strategy and for the cold-diffusion k-space sampler, single process, with a line "
            "mask on the phase-encode axis and no adapters, recorrupted_inference, "
            "coil_manifold_projection or compile; every other arm refuses to start "
            "(kspace_line_saliency_admission.REASONS)."
        ),
    )
    max_slices: int | None = Field(
        default=None,
        ge=1,
        description="Test slices probed, in loader order. null: 4 (single forward), 2 (sampler).",
    )
    line_stride: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Probe lines 0, s, 2s, ... along the phase-encode axis, one grid for drop-one and "
            "add-one. null: 1 (single forward), 4 (sampler)."
        ),
    )
    chunk: int = Field(
        default=16, ge=1, description="Perturbed copies per reconstruction call (peak memory)."
    )
    cascade_rung: float | None = Field(
        default=None,
        ge=1.0,
        description=(
            "Sampler only: the validation.cascade level whose rung mask is perturbed. null: the "
            "level nearest undersampling.base_acceleration (log ratio, ties to the lower), as "
            "logging.diagnostics.embeddings resolves it. A rung the schedule does not realise, "
            "or realises as the identity mask, refuses."
        ),
    )


class LoggingDiagnosticsConfigSchema(BaseModel):
    """Opt-in diagnostics; every default is off, so an arm without the block is unchanged."""

    model_config = _STRICT

    gradient_conflict: GradientConflictConfigSchema = Field(
        default_factory=GradientConflictConfigSchema
    )
    embeddings: EmbeddingsConfigSchema = Field(default_factory=EmbeddingsConfigSchema)
    kspace_line_saliency: KSpaceLineSaliencyConfigSchema = Field(
        default_factory=KSpaceLineSaliencyConfigSchema
    )
