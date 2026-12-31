"""The per-task launch pieces of ``campaign infer``: weights to grade and where the pass writes.

An inference task is the arm's own ``train --validate-only`` on one resolved checkpoint, so the run
scores the held-out test split exactly as the training run's own test pass did. It writes into
``<base>/<stem>/inference`` (keyed by :func:`spectramr.core.run_artifacts.pass_subdir` under a
reverse-loop or ``-O`` override) and never into the arm's run directory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from spectramr.core.run_artifacts import (
    CALIBRATE_RESIDUAL_KEY,
    CALIBRATE_RESIDUAL_OVERRIDE,
    LEGACY_TIMESTEPS_OVERRIDE_KEY,
    OBSERVED_INPUT_OVERRIDE_KEY,
    PE_GAP_RULE_OVERRIDE_KEY,
    REVERSE_MODE_OVERRIDE_KEY,
    TEST_PASS_ONLY_KEY,
    inference_dir,
)

SOURCE_JSON = "inference_source.json"


def checkpoint_for_task(checkpoints_file: str | Path, index: int, what: str = "checkpoint") -> str:
    """Line ``index`` of a frozen per-task list aligned with the manifest; a short or blank line raises."""
    lines = Path(checkpoints_file).read_text().splitlines()
    if not 0 <= index < len(lines) or not lines[index].strip():
        raise IndexError(
            f"{checkpoints_file} has no {what} for task {index} ({len(lines)} lines); "
            "the list is frozen next to the manifest and must stay aligned with it."
        )
    return lines[index].strip()


def legacy_timesteps_arg(text: str) -> int:
    """argparse type of ``--legacy-checkpoint-timesteps``: a positive integer, nothing else."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer T, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer T, got {value}")
    return value


def add_legacy_timesteps_flag(parser: argparse.ArgumentParser, scope: str) -> None:
    """``--legacy-checkpoint-timesteps T``, the same flag on every inference verb."""
    parser.add_argument(
        "--legacy-checkpoint-timesteps",
        type=legacy_timesteps_arg,
        default=None,
        metavar="T",
        help=(
            f"Assert that {scope} predating the timestep stamp was trained with T diffusion "
            "timesteps; sets model.model_kwargs.legacy_checkpoint_timesteps=T. T must equal the "
            "arm's own timesteps, and a stamped checkpoint must carry T. No default."
        ),
    )


#: ``kspace_geometry_stamp.PE_GAP_RULES``, spelt here so the parser does not load the
#: generator registry; a unit test pins the two equal.
PE_GAP_RULE_CHOICES: tuple[str, ...] = ("family", "column")


def add_pe_gap_rule_flag(parser: argparse.ArgumentParser, scope: str) -> None:
    """``--pe-gap-rule {family,column}``, the same flag on every inference verb."""
    parser.add_argument(
        "--pe-gap-rule",
        choices=PE_GAP_RULE_CHOICES,
        default=None,
        help=(
            f"Build the pe_gap geometry plane of {scope} under this rule; sets "
            "model.model_kwargs.kspace_pe_gap_rule. 'column' rebuilds the pre-change column gap "
            "for a checkpoint trained before the plane followed the mask family. Refused on an "
            "arm that builds no pe_gap plane. No default."
        ),
    )


CALIBRATE_RESIDUAL_FLAG = "--calibrate-residual"
#: Inference flags the calibration pass does not read; each is refused beside it.
CALIBRATE_RESIDUAL_CONFLICTS: dict[str, str] = {
    "test_split": "--test-split",
    "input": "--input",
    "output": "--output",
    "from_yaml": "--from-yaml",
    "check": "--check",
    "reverse_mode": "--reverse-mode",
    "reverse_observed_input": "--reverse-observed-input",
    "legacy_checkpoint_timesteps": "--legacy-checkpoint-timesteps",
    "pe_gap_rule": "--pe-gap-rule",
    "with_validation": "--with-validation",
}


def add_calibrate_residual_flag(parser: argparse.ArgumentParser, scope: str) -> None:
    """``--calibrate-residual``, the same flag on ``infer`` and ``campaign infer``."""
    parser.add_argument(
        CALIBRATE_RESIDUAL_FLAG,
        action="store_true",
        help=(
            f"Fit the Stage A residual kappa table of {scope} on data.source."
            "calibration_index_path (a validate-only pass) and write "
            "<checkpoint>.residual_calibration.json beside the checkpoint. Single GPU, one "
            "process; `infer` runs it in-process (on a cluster, via sbatch --wrap), `campaign "
            "infer` submits it as an array."
        ),
    )


def add_with_validation_flag(parser: argparse.ArgumentParser) -> None:
    """``--with-validation``, the same flag on ``infer --test-split`` and ``campaign infer``."""
    parser.add_argument(
        "--with-validation",
        action="store_true",
        help=(
            "Also run a full validation pass before the held-out test pass and write its "
            "metrics beside it. Off by default: only the test set is scored."
        ),
    )


def calibrate_residual_conflict(args: argparse.Namespace) -> str | None:
    """The first flag set beside ``--calibrate-residual`` that the calibration pass would ignore."""
    for attr, flag in CALIBRATE_RESIDUAL_CONFLICTS.items():
        if getattr(args, attr, None):
            return f"{CALIBRATE_RESIDUAL_FLAG} does not read {flag}; drop it"
    return None


#: Set on that ``-O`` action: it refuses the routing overrides a manifest array injects.
REGRADE_ONLY_ATTR = "regrade_only"


def add_inference_override_flag(parser: argparse.ArgumentParser, scope: str) -> None:
    """``-O/--override KEY=VALUE``, repeatable, on a verb that re-grades a frozen config."""
    action = parser.add_argument(
        "--override",
        "-O",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            f"Override a setting of {scope} after its frozen config is rebuilt, as `train -O` "
            "does; a value starting with [ or { is JSON (-O 'validation.scoring.compute=[\"psnr\"]'). "
            "Repeatable. The pass writes to inference/[reverse_<key>_]override_<hash>/ and "
            "stamps the list."
        ),
    )
    setattr(action, REGRADE_ONLY_ATTR, True)


#: The flag that owns each key, named when ``-O`` tries to set it.
_FLAG_OF_KEY = {
    REVERSE_MODE_OVERRIDE_KEY: "--reverse-mode",
    OBSERVED_INPUT_OVERRIDE_KEY: "--reverse-observed-input",
    LEGACY_TIMESTEPS_OVERRIDE_KEY: "--legacy-checkpoint-timesteps",
    PE_GAP_RULE_OVERRIDE_KEY: "--pe-gap-rule",
    CALIBRATE_RESIDUAL_KEY: CALIBRATE_RESIDUAL_FLAG,
    TEST_PASS_ONLY_KEY: "--with-validation",
}


def normalize_inference_overrides(raw: list[str] | None) -> list[str]:
    """``-O`` lines as frozen and hashed: canonical key, stripped value; raises on a bad one.

    A key an inference flag owns, a run-directory identity path the pass routes itself, any
    parent of either (a dict value would reach them), a repeated key and a malformed value are
    refused, so the list is exactly the caller's intent.
    """
    from spectramr.config.overrides import _parse_value
    from spectramr.config.schemas.renames import canonical_override_path
    from spectramr.infrastructure.validation.config_health_checker import IDENTITY_PATHS

    out: list[str] = []
    seen: set[str] = set()
    for line in raw or []:
        key, sep, value = line.partition("=")
        if not sep or not key.strip() or "\n" in line:
            raise ValueError(f"-O {line!r}: expected one KEY=VALUE")
        key, value = canonical_override_path(key.strip()), value.strip()
        if key in _FLAG_OF_KEY:
            raise ValueError(f"-O {key}: use {_FLAG_OF_KEY[key]}, which checks it against the arm")
        if key in IDENTITY_PATHS:
            raise ValueError(f"-O {key}: the pass routes its own output; it is not overridable")
        if covered := sorted(p for p in (*_FLAG_OF_KEY, *IDENTITY_PATHS) if p.startswith(f"{key}.")):
            raise ValueError(
                f"-O {key}: it contains {', '.join(covered)}, which -O may not set; "
                "override the leaves you mean instead"
            )
        if key in seen:
            raise ValueError(f"-O {key} is given twice")
        seen.add(key)
        _parse_value(value, key)
        out.append(f"{key}={value}")
    return out


def inference_run_dir(
    output_base: str | Path,
    config: str | Path,
    reverse_mode: str | None = None,
    reverse_observed_input: str | None = None,
    overrides: list[str] | tuple[str, ...] = (),
) -> Path:
    return inference_dir(
        Path(output_base) / Path(config).stem, reverse_mode, reverse_observed_input, overrides
    )


def inference_verb_args(checkpoint: str) -> list[str]:
    """Flags that make ``train`` grade ``checkpoint`` once, under the settings its run froze."""
    return ["--validate-only", "--resume", checkpoint, "--frozen-config"]


def write_source(
    run_dir: Path,
    *,
    checkpoint: str,
    config: str,
    settings: str,
    reverse_mode: str | None = None,
    reverse_observed_input: str | None = None,
    overrides: list[str] | None = None,
) -> Path:
    """Stamp what was graded, under which reverse loop and ``-O`` list, before the pass starts."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / SOURCE_JSON
    path.write_text(
        json.dumps(
            {
                "checkpoint": checkpoint,
                "config": config,
                "settings": settings,
                "git_head": head or None,
                # Present only under an override, so a default pass's stamp is unchanged.
                **({"reverse_sampling_mode": reverse_mode} if reverse_mode else {}),
                **(
                    {"reverse_observed_input": reverse_observed_input}
                    if reverse_observed_input
                    else {}
                ),
                **({"overrides": list(overrides)} if overrides else {}),
            },
            indent=2,
        )
    )
    return path


__all__ = [
    "CALIBRATE_RESIDUAL_CONFLICTS",
    "CALIBRATE_RESIDUAL_FLAG",
    "CALIBRATE_RESIDUAL_KEY",
    "CALIBRATE_RESIDUAL_OVERRIDE",
    "PE_GAP_RULE_CHOICES",
    "REGRADE_ONLY_ATTR",
    "SOURCE_JSON",
    "add_calibrate_residual_flag",
    "add_inference_override_flag",
    "add_legacy_timesteps_flag",
    "add_pe_gap_rule_flag",
    "calibrate_residual_conflict",
    "checkpoint_for_task",
    "inference_run_dir",
    "inference_verb_args",
    "legacy_timesteps_arg",
    "normalize_inference_overrides",
    "write_source",
]


def inference_flag_kwargs(args: argparse.Namespace) -> dict:
    """The flags ``infer`` and ``predict`` hand to both the preamble and the pipeline."""
    names = (
        "legacy_checkpoint_timesteps",
        "pe_gap_rule",
        "reverse_mode",
        "reverse_observed_input",
    )
    flags = {name: getattr(args, name, None) for name in names}
    return {"from_yaml": bool(getattr(args, "from_yaml", False)), **flags}
