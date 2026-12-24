"""Campaign Configuration Schema.

Pydantic v2 models for defining experiment campaigns — collections of
related experiments (baseline + variants) grouped by research question.

A campaign automates: define → submit → track → evaluate → compare.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from spectramr.config.schemas.campaign_declared import LPFTPairSchema, SourceRetentionSchema
from spectramr.config.schemas.campaign_kind import refuse_illegal_operations
from spectramr.config.schemas.enums import ConfigKind
from spectramr.config.schemas.evaluation_protocol import (
    EvaluationProtocolSchema,
    validate_protocol_reads,
)

__all__ = [
    "AblationAxisSchema",
    "CampaignConfigSchema",
    "CampaignExperimentSchema",
    "CheckpointFromSchema",
    "checkpoint_parents_of",
    "ConfigOverrideValue",
    "EvaluationConfigSchema",
    "SlurmDefaultsSchema",
    "StageGroupSchema",
    "override_assignments",
    "validate_config_override",
]


class SlurmDefaultsSchema(BaseModel):
    """Default SLURM parameters applied to all experiments in a campaign."""

    model_config = {"extra": "forbid", "frozen": True}

    # None by default: the job-script generator (slurm_backend.generate_job_script)
    # only emits a ``#SBATCH --partition`` directive when one is explicitly set,
    # because the target cluster has no dedicated "gpu" partition (GPUs are
    # requested via --gres). A default of "gpu" silently overrode that None for
    # every campaign job → ``sbatch: invalid partition specified`` (pitfall #15).
    partition: str | None = Field(default=None)
    time: str = Field(default="96:00:00")
    mem: str = Field(default="64GB")
    cpus_per_task: Annotated[int, Field(gt=0)] | Literal["auto"] = Field(
        default=8,
        description="Cores per task; 'auto' requests what an earlier run of the arm measured.",
    )
    gpus: int = Field(default=1, ge=0)
    nodes: int = Field(default=1, gt=0)
    ntasks: int = Field(default=1, gt=0)
    mail_type: str = Field(default="END,FAIL")


class CheckpointFromSchema(BaseModel):
    """Cross-stage checkpoint injection.

    Used in sequential campaigns to wire a parent stage's best checkpoint, else its
    latest step, into a child experiment's config. The file is chosen when the child
    job starts, after the parent finished; a parent that left none fails the child.
    """

    model_config = {"extra": "forbid", "frozen": True}

    stage: str = Field(
        description="Name of the parent stage_group to take the checkpoint from",
    )
    experiment: str = Field(
        description="Name of the experiment within that stage group",
    )
    inject_as: str = Field(
        default="model.checkpoint_path",
        description=(
            "Dot-separated config path to override with the resolved checkpoint "
            "(e.g. 'model.checkpoint_path' or 'training.multi.stages.0.checkpoint_path')"
        ),
    )


def checkpoint_parents_of(
    ref: CheckpointFromSchema | list[CheckpointFromSchema] | None,
) -> tuple[CheckpointFromSchema, ...]:
    """The parents one ``checkpoint_from`` value names, in source order; empty when unset."""
    if ref is None:
        return ()
    return tuple(ref) if isinstance(ref, list) else (ref,)


_SEED_SUFFIX = re.compile(r"_seed\d+$")

ConfigOverrideValue = str | int | float | bool


def override_assignments(overrides: dict[str, ConfigOverrideValue]) -> list[str]:
    """Render overrides as the ``key=value`` strings ``spectramr train --override`` parses."""
    return [f"{key}={value}" for key, value in overrides.items()]


def validate_config_override(key: str, value: ConfigOverrideValue) -> None:
    """Raise unless ``key`` names a declared settings leaf that accepts ``value``.

    Walks declared ``model_fields`` rather than loading an arm, because an
    ``extra="allow"`` block would accept a typo. The value checked is the one the
    train CLI will parse back from ``key=value``.
    """
    from pydantic import TypeAdapter, ValidationError

    from spectramr.config.overrides import _parse_value
    from spectramr.config.overrides_schema import _models_in
    from spectramr.config.schemas.renames import RENAMES, canonical_override_path
    from spectramr.config.settings import TrainingSettings

    text = str(value)
    if "\n" in text or "=" in key:
        raise ValueError(f"config_overrides {key!r}: key may not hold '=' nor value a newline")
    path = canonical_override_path(key).split(".")
    models: list[type[BaseModel]] = [TrainingSettings]
    field = None
    for depth, part in enumerate(path):
        if not models:
            raise ValueError(
                f"config_overrides key {key!r}: {'.'.join(path[:depth])!r} is not a config "
                "block, so it has no declared field to override"
            )
        field = next((m.model_fields[part] for m in models if part in m.model_fields), None)
        if field is None:
            hint = f" {RENAMES[key].message()}" if key in RENAMES else ""
            raise ValueError(
                f"config_overrides key {key!r}: {part!r} is not a declared field of "
                f"{'.'.join(path[:depth]) or 'the settings root'}.{hint}"
            )
        models = _models_in(field.annotation)
    if field is None or models:
        raise ValueError(f"config_overrides key {key!r} names a config block, not a leaf")
    try:
        # The field's metadata carries its constraints (ge, gt, ...); the bare annotation drops them.
        constrained = (
            Annotated[field.annotation, *field.metadata] if field.metadata else field.annotation
        )
        TypeAdapter(constrained).validate_python(_parse_value(text))
    except ValidationError as exc:
        raise ValueError(f"config_overrides {key!r}={text!r} is not valid there: {exc}") from exc


class CampaignExperimentSchema(BaseModel):
    """A single experiment within a campaign."""

    model_config = {"extra": "forbid", "frozen": True}

    name: str = Field(description="Human-readable label (e.g., 'Cold Diffusion VD')")
    config: str = Field(description="Path to experiment YAML config")
    role: Literal["baseline", "variant", "ablation"] = Field(default="variant")
    tags: dict[str, str] = Field(default_factory=dict)
    slurm_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Per-experiment SLURM overrides (time, mem, gpus, etc.)",
    )
    enabled: bool = Field(default=True, description="Set False to skip this experiment")
    kind: ConfigKind = Field(
        default=ConfigKind.TRAIN, description="'operation' runs `checkpoint-op run`; sequential only."
    )
    config_overrides: dict[str, ConfigOverrideValue] = Field(
        default_factory=dict,
        description=(
            "Dotted config path -> scalar for this arm only, passed to its train command "
            "as `-O path=value`; wins over the campaign-level config_overrides. Only "
            "applied when campaign execution is 'sequential'; the other modes refuse it."
        ),
    )

    @field_validator("config_overrides")
    @classmethod
    def _overrides_name_real_fields(
        cls, value: dict[str, ConfigOverrideValue]
    ) -> dict[str, ConfigOverrideValue]:
        for key, val in value.items():
            validate_config_override(key, val)
        return value
    checkpoint_from: CheckpointFromSchema | list[CheckpointFromSchema] | None = Field(
        default=None,
        description=(
            "Inject a checkpoint from a prior stage group's experiment. A list (one entry per "
            "source, in order) is for an operation arm that merges several parents; a train arm "
            "takes one. Only used when campaign execution is 'sequential'."
        ),
    )
    lpft: LPFTPairSchema | None = Field(
        default=None, description="Marks this arm as the fine-tune of an LP-FT pair; see LPFTPairSchema."
    )
    compare_to: list[str] = Field(
        default_factory=list,
        description=(
            "Names of the arms this variant/ablation is tested against. Empty keeps the "
            "default: tested against every baseline. Baselines cannot set it."
        ),
    )

    @field_validator("config")
    @classmethod
    def validate_config_extension(cls, value: str) -> str:
        """Ensure config path ends with .yaml."""
        if not value.endswith((".yaml", ".yml")):
            raise ValueError(f"Config must be a YAML file, got: {value}")
        return value

    @field_validator("checkpoint_from")
    @classmethod
    def _checkpoint_from_list_is_not_empty(
        cls, value: CheckpointFromSchema | list[CheckpointFromSchema] | None
    ) -> CheckpointFromSchema | list[CheckpointFromSchema] | None:
        if isinstance(value, list) and not value:
            raise ValueError("checkpoint_from is an empty list; name at least one parent or omit it")
        return value

    @property
    def checkpoint_parents(self) -> tuple[CheckpointFromSchema, ...]:
        """The parents ``checkpoint_from`` names, in source order; empty when it is unset."""
        return checkpoint_parents_of(self.checkpoint_from)

    @property
    def replicate_group(self) -> str:
        """Replicate group: ``tags.arm``, else the name with its ``_seedN`` suffix removed."""
        return self.tags.get("arm") or _SEED_SUFFIX.sub("", self.name)

    @model_validator(mode="after")
    def _validate_pairing_tags(self) -> CampaignExperimentSchema:
        """Reject pairing declarations the evaluator would otherwise ignore."""
        if self.compare_to:
            if self.role == "baseline":
                raise ValueError(f"Baseline '{self.name}' cannot declare compare_to")
            if self.name in self.compare_to:
                raise ValueError(f"Experiment '{self.name}' cannot compare_to itself")
            if len(set(self.compare_to)) != len(self.compare_to):
                raise ValueError(f"Experiment '{self.name}' lists a compare_to target twice")
            if "seed" in self.tags:
                raise ValueError(
                    f"Experiment '{self.name}' sets both compare_to and tags.seed; "
                    "declare compare_to on the un-replicated arm"
                )
        if "seed" in self.tags and not self.tags["seed"].isdigit():
            raise ValueError(
                f"tags.seed of '{self.name}' must be an integer, got {self.tags['seed']!r}"
            )
        return self


class AblationAxisSchema(BaseModel):
    """Parameter sweep axis for ablation studies.

    Specifies a config path and the values to sweep over.
    Multiple axes create a grid (or random sample) of configs.
    """

    model_config = {"extra": "forbid", "frozen": True}

    config_path: str = Field(
        description="Dot-separated path in the YAML config "
        "(e.g., 'objectives.reconstruction.lambda_l1')"
    )
    values: list[Any] = Field(
        min_length=2,
        description="Values to sweep over (at least 2)",
    )
    label: str = Field(
        default="",
        description="Short label for plots (defaults to last segment of config_path)",
    )

    @model_validator(mode="before")
    @classmethod
    def _auto_label(cls, data: Any) -> Any:
        """Auto-generate label from config_path if not provided."""
        if isinstance(data, dict):
            if not data.get("label") and data.get("config_path"):
                data["label"] = data["config_path"].rsplit(".", maxsplit=1)[-1]
        return data


class EvaluationConfigSchema(BaseModel):
    """Configuration for post-training comparative evaluation."""

    model_config = {"extra": "forbid", "frozen": True}

    metrics: list[str] = Field(
        default=["psnr", "ssim", "lpips"],
        description="Metrics to compute during evaluation",
    )
    n_bootstrap: int = Field(default=10_000, gt=0)
    confidence: float = Field(default=0.95, gt=0, lt=1)
    significance_level: float = Field(default=0.05, gt=0, lt=1)
    # PR-6 H4: accept Holm-Bonferroni + Benjamini-Hochberg aliases.
    correction_method: Literal[
        "bonferroni",
        "holm_bonferroni",
        "fdr",
        "fdr_bh",
        "benjamini_hochberg",
    ] = Field(default="fdr")
    compute_uncertainty: bool = Field(default=True)
    generate_plots: bool = Field(default=True)
    export_latex: bool = Field(default=True)
    per_sample_inference: bool = Field(
        default=True,
        description="Run inference on shared test set to get per-sample metrics",
    )
    batch_size: int = Field(default=4, gt=0, description="Batch size for inference")
    source_retention: SourceRetentionSchema | None = Field(
        default=None, description="Required by any arm that sets training.fine_tune.anchor (F5)."
    )
    held_out_site: str | None = Field(
        default=None,
        description="The OOD target site (F4): no arm trains on it; an arm naming test_sites or train_sites names this one.",
    )


class StageGroupSchema(BaseModel):
    """A named group of experiments that execute together.

    Used in sequential campaigns to define execution ordering.
    All experiments within a stage group are submitted in parallel.
    Stage groups execute sequentially based on ``depends_on`` edges.

    Example::

        stage_groups:
          - name: pretrain_vae
            experiments:
              - name: vae_base
                config: experiments/vae.yaml
                role: baseline
          - name: train_ldm
            depends_on: [pretrain_vae]
            experiments:
              - name: ldm_ddpm
                config: experiments/ldm.yaml
                checkpoint_from:
                  stage: pretrain_vae
                  experiment: vae_base
    """

    model_config = {"extra": "forbid", "frozen": True}

    name: str = Field(description="Unique stage group identifier")
    description: str = Field(default="")
    depends_on: list[str] = Field(
        default_factory=list,
        description="Names of stage groups that must complete before this one starts",
    )
    experiments: list[CampaignExperimentSchema] = Field(
        min_length=1,
        description="Experiments to run in this stage (submitted in parallel)",
    )
    slurm_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="SLURM overrides applied to all experiments in this group",
    )


class CampaignConfigSchema(BaseModel):
    """Top-level campaign definition.

    Groups experiments under a single research question with shared
    evaluation protocol and optional ablation sweeps.

    Supports two execution modes:

    - ``parallel`` (default): All experiments submitted at once, no ordering.
    - ``sequential``: Experiments grouped into ``stage_groups`` with
      dependency edges.  Each stage group is submitted only after its
      parents complete (SLURM ``--dependency=afterok``).
    """

    model_config = {"extra": "forbid", "frozen": True}

    name: str = Field(description="Campaign identifier (e.g., 'kspace_recon_shootout')")
    description: str = Field(default="", description="Human-readable description")
    task: str = Field(
        default="",
        description="Reference to task YAML (optional, for documentation)",
    )
    test_manifest: str = Field(
        default="",
        description="Path to shared test set manifest for evaluation",
    )

    # Execution mode
    execution: Literal["parallel", "sequential", "array"] = Field(
        default="parallel",
        description=(
            "'parallel' submits each arm as its own sbatch job; 'sequential' "
            "uses stage_groups with afterok dependencies; 'array' submits the "
            "whole flat 'experiments' list as ONE SLURM job array (a single "
            "tracked job id + '%N' concurrency throttle, one sbatch call)."
        ),
    )

    #: Max array tasks running at once in ``execution: array`` mode — the ``%N``
    #: throttle on ``#SBATCH --array=0-(M-1)%N``. Ignored by the parallel /
    #: sequential paths. Default 8 mirrors the standalone array dispatcher
    #: (``scripts/training/submit_experiment_array.sh`` CONCURRENCY default).
    array_concurrency: int = Field(default=8, gt=0)

    # Parallel mode: flat list of experiments
    experiments: list[CampaignExperimentSchema] = Field(
        default_factory=list,
        description="List of experiments (used in parallel mode)",
    )

    # Sequential mode: ordered stage groups
    stage_groups: list[StageGroupSchema] = Field(
        default_factory=list,
        description="Ordered stage groups with dependencies (used in sequential mode)",
    )

    ablation_axes: list[AblationAxisSchema] = Field(
        default_factory=list,
        description="Parameter sweep axes for ablation mode",
    )

    evaluation: EvaluationConfigSchema = Field(
        default_factory=EvaluationConfigSchema,
    )

    slurm_defaults: SlurmDefaultsSchema = Field(
        default_factory=SlurmDefaultsSchema,
    )

    protocol: EvaluationProtocolSchema | None = Field(
        default=None,
        description="Final-evaluation protocol (seeds, shift tags, effective robustness); absent = off",
    )

    output_dir: str = Field(
        default="",
        description="Override output directory (defaults to experiments/results/campaigns/<name>)",
    )

    config_overrides: dict[str, ConfigOverrideValue] = Field(
        default_factory=dict,
        description=(
            "Dotted config path -> scalar applied to EVERY arm in every execution mode, "
            "forwarded as `spectramr train --override path=value`. An arm's own "
            "config_overrides wins over this on the same key. Each key must be a declared "
            "settings field and its value must validate there."
        ),
    )

    @field_validator("config_overrides")
    @classmethod
    def _campaign_overrides_name_real_fields(
        cls, value: dict[str, ConfigOverrideValue]
    ) -> dict[str, ConfigOverrideValue]:
        for key, val in value.items():
            validate_config_override(key, val)
        return value

    @model_validator(mode="after")
    def _overrides_spare_ablation_axes(self) -> CampaignConfigSchema:
        """A campaign override on a swept path would flatten the sweep to one value."""
        from spectramr.config.schemas.renames import canonical_override_path

        swept = {canonical_override_path(a.config_path) for a in self.ablation_axes}
        hit = sorted(k for k in self.config_overrides if canonical_override_path(k) in swept)
        if hit:
            raise ValueError(f"config_overrides {hit} set a path an ablation axis sweeps")
        return self

    def overrides_for(self, experiment: CampaignExperimentSchema) -> dict[str, ConfigOverrideValue]:
        """Campaign overrides then the arm's own, so the arm's value is applied last and wins."""
        return {**self.config_overrides, **experiment.config_overrides}

    @model_validator(mode="before")
    @classmethod
    def _auto_output_dir(cls, data: Any) -> Any:
        """Auto-generate output_dir from campaign name if not specified."""
        if isinstance(data, dict):
            if not data.get("output_dir") and data.get("name"):
                data["output_dir"] = f"experiments/results/campaigns/{data['name']}"
        return data

    @model_validator(mode="after")
    def _validate_execution_mode(self) -> CampaignConfigSchema:
        """Ensure correct fields are populated for the chosen execution mode."""
        if self.execution == "sequential":
            if not self.stage_groups:
                raise ValueError("Sequential campaigns require 'stage_groups' to be defined")
            if self.experiments:
                raise ValueError("Sequential campaigns must use 'stage_groups', not 'experiments'")
            if self.ablation_axes:
                raise ValueError(
                    "ablation_axes is not expanded in execution: sequential (its arms are written "
                    "by hand in stage_groups); remove ablation_axes or use another execution mode"
                )
            # Validate depends_on references
            group_names = {g.name for g in self.stage_groups}
            for group in self.stage_groups:
                for dep in group.depends_on:
                    if dep not in group_names:
                        raise ValueError(
                            f"Stage group '{group.name}' depends on unknown "
                            f"group '{dep}'. Available: {group_names}"
                        )
            # Validate checkpoint_from references
            for group in self.stage_groups:
                for exp in group.experiments:
                    for ref in exp.checkpoint_parents:
                        if ref.stage not in group_names:
                            raise ValueError(
                                f"Experiment '{exp.name}' references unknown "
                                f"stage '{ref.stage}' in checkpoint_from"
                            )
                        # Verify the referenced experiment exists
                        ref_group = next(g for g in self.stage_groups if g.name == ref.stage)
                        ref_names = {e.name for e in ref_group.experiments}
                        if ref.experiment not in ref_names:
                            raise ValueError(
                                f"Experiment '{exp.name}' references unknown "
                                f"experiment '{ref.experiment}' in stage "
                                f"'{ref.stage}'. Available: {ref_names}"
                            )
        elif self.execution == "array":
            # 'array' fans the flat experiments list over a single SLURM job
            # array; stage_groups (sequential-only) are a config mistake here.
            if not self.experiments:
                raise ValueError("Array campaigns require 'experiments' to be defined")
            if self.stage_groups:
                raise ValueError(
                    "Array campaigns use the flat 'experiments' list, not "
                    "'stage_groups' (those belong to execution: sequential)"
                )
        else:
            if not self.experiments and not self.stage_groups:
                raise ValueError("Parallel campaigns require 'experiments' to be defined")
        return self

    @model_validator(mode="after")
    def _overrides_need_sequential_execution(self) -> CampaignConfigSchema:
        """Only the sequential submitter forwards ``config_overrides`` to the train command."""
        if self.execution == "sequential":
            return self
        declaring = [e.name for e in self.all_declared_experiments if e.config_overrides]
        if declaring:
            raise ValueError(
                f"config_overrides is only applied in execution: sequential, but execution is "
                f"{self.execution!r} and {declaring} declare it."
            )
        return self

    @model_validator(mode="after")
    def _operations_need_sequential_execution(self) -> CampaignConfigSchema:
        refuse_illegal_operations(self.execution, self.all_declared_experiments, self.overrides_for)
        return self

    @model_validator(mode="after")
    def _validate_protocol(self) -> CampaignConfigSchema:
        """Refuse protocol fields no code reads yet, and shift or ER declarations that cannot run."""
        validate_protocol_reads(self.protocol, {e.name for e in self.all_declared_experiments})
        return self

    @model_validator(mode="after")
    def _validate_compare_targets(self) -> CampaignConfigSchema:
        """Validate compare_to targets and that every seeded arm has a replicate partner."""
        names = [e.name for e in self.all_declared_experiments]
        known = set(names)
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes and any(e.compare_to or "seed" in e.tags for e in self.all_declared_experiments):
            raise ValueError(
                f"Duplicate experiment names {dupes}: compare_to and tags.seed resolve arms by name"
            )
        replicates = Counter(e.replicate_group for e in self.enabled_experiments if "seed" in e.tags)
        lonely = sorted(g for g, count in replicates.items() if count == 1)
        if lonely:
            raise ValueError(
                f"Seeded arms {lonely} are alone in their replicate group: a single seed is "
                "not a replicate. Add the other seeds, or drop tags.seed"
            )
        for exp in self.all_declared_experiments:
            missing = [t for t in exp.compare_to if t not in known]
            if missing:
                raise ValueError(
                    f"Experiment '{exp.name}' compare_to names unknown experiments {missing}. "
                    f"Available: {sorted(known)}"
                )
        return self

    @property
    def all_declared_experiments(self) -> list[CampaignExperimentSchema]:
        """Return all experiments from both modes (flat + stage groups)."""
        all_exps: list[CampaignExperimentSchema] = list(self.experiments)
        for group in self.stage_groups:
            all_exps.extend(group.experiments)
        return all_exps

    @property
    def enabled_experiments(self) -> list[CampaignExperimentSchema]:
        """Return only enabled experiments (from both modes)."""
        return [e for e in self.all_declared_experiments if e.enabled]

    @property
    def baseline_experiments(self) -> list[CampaignExperimentSchema]:
        """Return experiments marked as baseline."""
        return [e for e in self.enabled_experiments if e.role == "baseline"]

    @property
    def variant_experiments(self) -> list[CampaignExperimentSchema]:
        """Return experiments marked as variant."""
        return [e for e in self.enabled_experiments if e.role == "variant"]

    @classmethod
    def from_yaml(cls, path: str) -> CampaignConfigSchema:
        """Load campaign config from YAML file.

        Args:
            path: Path to campaign YAML file.

        Returns:
            Validated CampaignConfigSchema instance.

        Raises:
            FileNotFoundError: If path does not exist.
            ValidationError: If YAML content is invalid.
        """
        from pathlib import Path as _Path

        from spectramr.config.io import load_yaml_strict

        config_path = _Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Campaign config not found: {path}")

        with open(config_path) as f:
            data = load_yaml_strict(f)

        return cls.model_validate(data)
