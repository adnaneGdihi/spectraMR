"""The HPO study file: one schema, strict spelling, every field read.

A study file names a base arm and the experiment to run on it: an objective list, the parameters
that make up the search space, and the run controls. The user's ``parameters`` are the search
space; the strategy's default table joins it only when the file says ``space: default``. A control
the file leaves out takes the default declared here, and the manifest records the effective value.

Spelling is closed: ``dist`` is required, bounds are YAML numbers (``1e-5`` is a string to YAML; write
``1.0e-05``), integer distributions take integers, ``low < high`` (and ``low > 0`` for log
distributions), and ``choices`` are scalars of one type. There are no aliases and no shorthand.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from spectramr.config.schemas.hpo_parameter_specs import (  # noqa: F401
    Categorical,
    IntLogUniform,
    IntUniform,
    LogUniform,
    ParameterSpec,
    Uniform,
)
from spectramr.config.schemas.renames import RenameRecord, reject_renamed_keys


class Objective(BaseModel):
    """One objective: an exact ``validation_metrics.csv`` column and the direction to move it."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    metric: str = Field(min_length=1)
    direction: Literal["minimize", "maximize"]


_STUDY_RENAMES = {
    "n_trials": RenameRecord(
        legacy="n_trials",
        canonical="num_trials",
        since="2026-12-01",
        reason="Counts are `num_<thing>` (test_naming_convention).",
        migratable=False,
    )
}


# The study seed has one source, the base arm's `run.seeds.hpo_study`; the old spelling is refused.
_SAMPLER_SEED_RENAME = {
    "sampler.seed": RenameRecord(
        legacy="sampler.seed",
        canonical="run.seeds.hpo_study",
        since="2026-11-29",
        reason="The study seed is the base arm's `run.seeds.hpo_study` (or `spectramr hpo --seed`).",
        mount="sampler",
        migratable=False,
    )
}


#: Tuner names the Optuna backend cannot run, each with the reason (SPEC-LIFECYCLE-001 H2).
UNSUPPORTED_TUNERS: dict[str, str] = {
    "bohb": "bohb is not supported: Optuna has no BOHB sampler; use `sampler: tpe` with `pruner: hyperband`",
    "pbt": "pbt is not supported: population-based training mutates a live trial, which the one-process-per-trial runner cannot do",
    "asha": "asha is not a name here: write `successive_halving` (Optuna's asynchronous successive halving) under `pruner`",
}


def _refuse_unsupported(v: Any) -> Any:
    if isinstance(v, str) and v in UNSUPPORTED_TUNERS:
        raise ValueError(UNSUPPORTED_TUNERS[v])
    return v


class Sampler(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: Literal["tpe", "random", "cmaes", "nsgaii"] = "tpe"
    _reject_seed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("sampler", table=_SAMPLER_SEED_RENAME))  # type: ignore[arg-type]
    )

    @field_validator("name", mode="before")
    @classmethod
    def _named_refusal(cls, v: Any) -> Any:
        return _refuse_unsupported(v)


class Fidelity(BaseModel):
    """The ``fidelity:`` block of a study that prunes (SPEC-LIFECYCLE-001 H3).

    ``min_resource`` is the first rung (iterations); ``reduction_factor`` is the keep ratio of
    successive halving and Hyperband; ``min_spearman`` is the lowest rank correlation between the
    metric at the first rung and the final metric that still licenses pruning.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    pilot_report: Path
    min_resource: StrictInt = Field(ge=1)
    reduction_factor: StrictInt = Field(default=3, ge=2)
    min_spearman: StrictInt | StrictFloat = Field(default=0.7, gt=0.0, le=1.0)


class Select(BaseModel):
    """Which Pareto member a multi-objective study exports: the best on ``metric``."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    metric: str = Field(min_length=1)


class HPOStudySchema(BaseModel):
    """A study file. Defaults below are the documented run controls."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("", table=_STUDY_RENAMES, removals={}))  # type: ignore[arg-type]
    )

    base: str = Field(min_length=1, description="Path of the base training arm (config 1.0).")
    objective: list[Objective] = Field(min_length=1)
    select: Select | None = None
    space: Literal["default"] | None = None
    parameters: dict[str, ParameterSpec] = Field(default_factory=dict)
    num_trials: StrictInt = Field(default=20, ge=1)
    timeout_hours: StrictInt | StrictFloat | None = Field(default=None, gt=0)
    max_iterations_per_trial: StrictInt | None = Field(default=None, ge=1)
    sampler: Sampler = Field(default_factory=Sampler)
    pruner: Literal["none", "median", "hyperband", "successive_halving"] = "none"
    fidelity: Fidelity | None = None
    storage: str | None = None
    output_dir: str | None = None

    @field_validator("pruner", mode="before")
    @classmethod
    def _named_refusal(cls, v: Any) -> Any:
        return _refuse_unsupported(v)

    @field_validator("objective", mode="before")
    @classmethod
    def _one_or_many(cls, v: Any) -> Any:
        return [v] if isinstance(v, dict) else v

    @model_validator(mode="after")
    def _coherent(self) -> HPOStudySchema:
        metrics = [o.metric for o in self.objective]
        if len(set(metrics)) != len(metrics):
            raise ValueError(f"objective lists a metric twice: {metrics}; list each once")
        if self.select is not None:
            if len(metrics) < 2:
                raise ValueError(
                    "`select` picks a member of a Pareto front, so it needs two or more "
                    "objectives; remove it (a single objective exports its best trial)"
                )
            if self.select.metric not in metrics:
                raise ValueError(
                    f"select.metric {self.select.metric!r} is not one of the objectives {metrics}; "
                    "name one of them"
                )
        if len(metrics) > 1 and self.pruner != "none":
            raise ValueError(
                "pruning needs intermediate values, which Optuna does not allow in a "
                "multi-objective study; set `pruner: none` or keep one objective"
            )
        return self

    @classmethod
    def from_yaml(cls, path: str) -> HPOStudySchema:
        from spectramr.config.io import read_yaml_dict

        raw = read_yaml_dict(path)
        if "config_version" in raw:
            raise ValueError(
                f"{path} declares config_version, so the corpus gates would load it as a training "
                "arm; a study file is not an arm, remove the key"
            )
        return cls.model_validate(raw)

    def with_overrides(self, **cli: Any) -> HPOStudySchema:
        """Command-line overrides (``num_trials``, ``timeout_hours``, ``output_dir``), re-validated."""
        data = self.model_dump(by_alias=True, exclude_unset=True)
        data.update({k: v for k, v in cli.items() if v is not None})
        return type(self).model_validate(data)
