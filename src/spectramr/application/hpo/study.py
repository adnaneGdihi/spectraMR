"""Resolve a study file against its base arm: the searched space, the effective controls, the manifest.

The user's ``parameters`` are the space; the strategy's default table joins it only when the file
says ``space: default``. A control the file leaves out takes the default declared in
``HPOStudySchema`` and is listed in the manifest, so the effective values are visible.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from spectramr.application.hpo.strategy_spaces import default_space, resolve_strategy_class
from spectramr.application.hpo.validation import HPOSearchSpaceError, validate_search_space
from spectramr.config.io import read_yaml_dict
from spectramr.config.schemas.hpo_study import HPOStudySchema
from spectramr.config.schemas.renames import canonical_override_path
from spectramr.config.schemas.seeds import RunSeedsSchema
from spectramr.config.settings import TrainingSettings
from spectramr.core.metrics.metric_directions import resolve_direction
from spectramr.core.seeding import SEED_FORMULA, SEED_RULE_VERSION, SeedPlan

_CONTROLS = (
    "num_trials",
    "timeout_hours",
    "max_iterations_per_trial",
    "sampler",
    "pruner",
    "fidelity",
    "storage",
    "output_dir",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def study_identity_extras(settings: Any) -> dict[str, str | None]:
    """Identity entries beyond the base arm's bytes (SPEC-LIFECYCLE-001 H10).

    The resolved-config fingerprint, plus one ``manifest_sha256:<field>`` per declared
    ``data.source`` index manifest, hashed over its bytes (``None`` when the file is absent here).
    Host-side, once per run; each manifest is read once.
    """
    from spectramr.infrastructure.logging.provenance import config_fingerprint

    out: dict[str, str | None] = {"config_fingerprint": config_fingerprint(settings)}
    source = settings.data.source
    for field in sorted(type(source).model_fields):
        value = getattr(source, field)
        if field.endswith("index_path") and isinstance(value, str):
            path = Path(value)
            out[f"manifest_sha256:{field}"] = _sha256(path) if path.is_file() else None
    return out


def study_name(study_path: Path) -> str:
    """The study name: the study file's name without ``.yaml`` and ``.hpo``."""
    return study_path.name.removesuffix(".yaml").removesuffix(".hpo")


@dataclass(frozen=True)
class ResolvedStudy:
    study: HPOStudySchema
    study_path: Path
    base_path: Path
    base_dict: dict[str, Any]
    settings: Any
    strategy_cls: type
    space: dict[str, Any]
    max_iterations: int
    output_dir: Path
    storage: str  # an Optuna storage URL, or "journal:<path>" for the default journal file

    @property
    def study_seed(self) -> tuple[int, str]:
        """The study's own seed and where it came from; never the arm's ``run.seed``."""
        arm = self.settings.run.seeds.hpo_study
        return (0, "default") if arm is None else (arm, "run.seeds.hpo_study")

    @property
    def plan(self) -> SeedPlan:
        """The study's seed plan: its own master, so trial seeds never follow the arm's run.seed."""
        return SeedPlan(master=self.study_seed[0])

    def seed_record(self) -> dict[str, Any]:
        seed, source = self.study_seed
        return {
            "study": seed,
            "source": source,
            "rule_version": SEED_RULE_VERSION,
            "formula": SEED_FORMULA,
            "sampler_stream": "hpo_study[trials_before]",
            "trial_stream": "hpo_trial[trial] -> the trial's run.seed",
        }

    @cached_property
    def name(self) -> str:
        return study_name(self.study_path)

    def identity(self) -> dict[str, Any]:
        """What must match for two sessions to be the same study (budget is excluded)."""
        return dict(self._identity)

    @cached_property
    def _identity(self) -> dict[str, Any]:
        # Hashes every index manifest, so it is computed once per resolved study.
        s = self.study
        return {
            "base": str(self.base_path),
            "base_sha256": _sha256(self.base_path),
            "strategy_class": f"{self.strategy_cls.__module__}.{self.strategy_cls.__name__}",
            "objective": [o.model_dump() for o in s.objective],
            "space": {p: spec.model_dump(by_alias=True) for p, spec in self.space.items()},
            "max_iterations_per_trial": self.max_iterations,
            "sampler": s.sampler.name,
            "pruner": s.pruner,
            "study_seed": self.study_seed[0],
            "seed_rule_version": SEED_RULE_VERSION,
            **study_identity_extras(self.settings),
        }

    def manifest(self) -> dict[str, Any]:
        import optuna

        ident = self.identity()
        s = self.study
        declared = set(s.model_fields_set)
        return {
            "identity": ident,
            "identity_sha256": hashlib.sha256(
                json.dumps(ident, sort_keys=True, default=str).encode()
            ).hexdigest(),
            "study_file": str(self.study_path),
            "study_file_sha256": _sha256(self.study_path),
            "effective_controls": {
                "num_trials": s.num_trials,
                "timeout_hours": s.timeout_hours,
                "max_iterations_per_trial": self.max_iterations,
                "sampler": s.sampler.model_dump(),
                "pruner": s.pruner,
                "fidelity": None if s.fidelity is None else s.fidelity.model_dump(mode="json"),
                "storage": self.storage,
                "output_dir": str(self.output_dir),
            },
            "seeds": self.seed_record(),
            "fidelity_pilot_sha256": (
                _sha256(Path(s.fidelity.pilot_report)) if s.fidelity is not None else None
            ),
            "controls_defaulted": sorted(c for c in _CONTROLS if c not in declared),
            "spectramr_git_sha": _git_sha(),
            "optuna_version": optuna.__version__,
        }


def _no_seed_in_space(space: dict[str, Any]) -> None:
    for path in space:
        if canonical_override_path(path).split(".")[:2] in (["run", "seed"], ["run", "seeds"]):
            raise HPOSearchSpaceError(
                f"the search space names {path!r}: trial seeds derive from the study seed "
                "(run.seeds.hpo_study), so a seed cannot be a searched parameter."
            )


def _check_directions(study: HPOStudySchema) -> None:
    for o in study.objective:
        known = resolve_direction(o.metric)
        if known is None:
            continue
        declared = o.direction == "maximize"
        if known != declared:
            want = "maximize" if known else "minimize"
            raise HPOSearchSpaceError(
                f"objective {o.metric!r} is declared `{o.direction}`, but the metric registry "
                f"says it is better when {'higher' if known else 'lower'}. Set `direction: {want}`."
            )


def resolve_study(
    study: HPOStudySchema, study_path: str | Path, seed: int | None = None
) -> ResolvedStudy:
    """Load the base arm, build and validate the space, and fill the effective controls.

    ``seed`` (``spectramr hpo --seed``) replaces the base arm's ``run.seeds.hpo_study``.
    """
    study_path = Path(study_path)
    base_path = Path(study.base)
    if not base_path.is_file():
        raise HPOSearchSpaceError(
            f"base arm {study.base!r} does not exist; set `base` to a training arm path."
        )
    _check_directions(study)
    base_dict = read_yaml_dict(base_path)
    settings = TrainingSettings.from_yaml(base_path)
    if seed is not None:
        seeds = RunSeedsSchema.model_validate({**settings.run.seeds.model_dump(), "hpo_study": seed})
        settings = settings.model_copy(
            update={"run": settings.run.model_copy(update={"seeds": seeds})}
        )
    cls = resolve_strategy_class(settings)

    space: dict[str, Any] = {}
    if study.space == "default":
        space.update(default_space(settings, cls))
    space.update(study.parameters)
    if not space:
        missing = (
            f"`space: default` has no active knob on {cls.__name__}; add `parameters`."
            if study.space == "default"
            else "the study searches nothing: add `parameters`, or `space: default` for the "
            f"{cls.__name__} defaults."
        )
        raise HPOSearchSpaceError(missing)
    _no_seed_in_space(space)
    validate_search_space(space, base_dict, settings, cls)

    max_iter = study.max_iterations_per_trial
    if max_iter is None:
        max_iter = int(getattr(settings.training, "max_iterations", -1) or -1)
        if max_iter < 1:
            raise HPOSearchSpaceError(
                f"the base arm sets training.max_iterations={max_iter} (epoch-bounded), so no trial "
                "budget can be inherited; set `max_iterations_per_trial` in the study file."
            )
    out_dir = Path(study.output_dir) if study.output_dir else None
    if out_dir is None:
        base_out = settings.training.output_dir or "experiments/results"
        out_dir = Path(base_out) / "hpo" / study_name(study_path)
    storage = study.storage or f"journal:{out_dir / 'study.journal'}"
    return ResolvedStudy(
        study, study_path, base_path, base_dict, settings, cls, space, max_iter, out_dir, storage
    )


def check_resume(new: dict[str, Any], existing: dict[str, Any]) -> None:
    """Raise unless the stored identity equals the new one; the budget is never compared."""
    if new["identity"] == existing.get("identity"):
        return
    old = existing.get("identity", {})
    diff = sorted(
        k for k in set(new["identity"]) | set(old) if new["identity"].get(k) != old.get(k)
    )
    raise HPOSearchSpaceError(
        f"this output directory holds a different study (changed: {', '.join(diff)}). "
        "Use a new `output_dir` to start a new study, or restore the changed fields to resume."
    )


def refuse_prefix_trials(
    name: str, *, n_trials: int, stored_directions: list[str], has_manifest: bool, declared: list[str]
) -> None:
    """Refuse to resume a study whose stored trials predate the direction fix.

    Those trials were scored by a study that minimised a negated objective, so its "best" is the
    worst. A study without a manifest never ran under the identity-recording code; one whose stored
    Optuna directions differ from the declared ones chose its trials under another objective.
    """
    if n_trials == 0:
        return
    if not has_manifest or stored_directions != declared:
        raise HPOSearchSpaceError(
            f"study {name!r} holds {n_trials} trial(s) from before the direction fix "
            f"(stored directions {stored_directions}, declared {declared}, "
            f"manifest {'present' if has_manifest else 'absent'}): its optimum is not trustworthy. "
            "Use a new `output_dir` to start the study again."
        )
