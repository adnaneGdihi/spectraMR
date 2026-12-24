"""Names of run-directory artifacts that more than one layer reads or writes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

#: ``<arm>/inference/``: the held-out test pass `campaign infer` re-runs from a saved checkpoint.
INFERENCE_SUBDIR = "inference"
#: ``<run>/final_eval.json``: the held-out test pass, ``{metric: {case: value}}`` or pass means.
FINAL_EVAL_JSON = "final_eval.json"
#: ``<run>/test/``: that pass's per-slice rows (``validation_batches.csv``) and slices.
TEST_SUBDIR = "test"
#: ``<run>/sampler_sweep.json``: the ``validation.sampling.sweep`` points beside ``final_eval.json``.
SAMPLER_SWEEP_JSON = "sampler_sweep.json"
#: ``<run>/test/sweep/<axis>_<value>/``: one sweep point's per-slice rows.
SWEEP_SUBDIR = "sweep"
#: ``<arm>/inference/parity.json``: whether that re-run reproduced the training-time test pass.
PARITY_JSON = "parity.json"
#: ``<arm>/inference/reverse_<mode>[_<obs>]/``: a re-run under an overridden reverse loop.
REVERSE_SUBDIR_PREFIX = "reverse_"


#: ``<arm>/inference/[reverse_<mode>[_<obs>]_]override_<hash>/``: a re-run under a caller's ``-O`` set.
OVERRIDE_SUBDIR_PREFIX = "override_"


#: The frozen overrides a reverse-loop pass applies; a task reads its directory key back from them.
REVERSE_MODE_OVERRIDE_KEY = "model.model_kwargs.reverse_sampling_mode"
OBSERVED_INPUT_OVERRIDE_KEY = "model.model_kwargs.reverse_observed_input"
#: The keys of ``--legacy-checkpoint-timesteps`` and ``--pe-gap-rule``; a unit test pins the knobs.
LEGACY_TIMESTEPS_OVERRIDE_KEY = "model.model_kwargs.legacy_checkpoint_timesteps"
PE_GAP_RULE_OVERRIDE_KEY = "model.model_kwargs.kspace_pe_gap_rule"
#: The key ``--calibrate-residual`` sets on the frozen settings; the flag owns it.
CALIBRATE_RESIDUAL_KEY = "validation.sampling.residual.calibrate"
#: The override line a calibration pass runs under (and keys its ``inference/`` child by).
CALIBRATE_RESIDUAL_OVERRIDE = f"{CALIBRATE_RESIDUAL_KEY}=true"
#: Whether a held-out re-grade scores the test set alone; ``--with-validation`` owns it.
TEST_PASS_ONLY_KEY = "training.test_pass_only"
#: Keys an inference flag owns; a caller's ``-O`` may not set them, so the rest of a list is its own.
FLAG_OWNED_OVERRIDE_KEYS = frozenset(
    {
        REVERSE_MODE_OVERRIDE_KEY,
        OBSERVED_INPUT_OVERRIDE_KEY,
        LEGACY_TIMESTEPS_OVERRIDE_KEY,
        PE_GAP_RULE_OVERRIDE_KEY,
        TEST_PASS_ONLY_KEY,
    }
)


def scores_test_pass_only(config: Any) -> bool:
    """Whether the run grades only the held-out test set (:data:`TEST_PASS_ONLY_KEY`)."""
    return getattr(getattr(config, "training", None), "test_pass_only", False) is True


def validation_pass_override(with_validation: bool, overrides: Iterable[str]) -> str:
    """The line that skips a re-grade's validation pass, or keeps it.

    A calibration is fitted on that pass, so it always keeps it. The value is spelled out
    both ways because the run's frozen config may already set the key.
    """
    keep = with_validation or CALIBRATE_RESIDUAL_OVERRIDE in overrides
    return f"{TEST_PASS_ONLY_KEY}={'false' if keep else 'true'}"


def user_overrides_from_lines(lines: Iterable[str]) -> list[str]:
    """The ``-O`` lines of a frozen override list: every ``key=value`` no inference flag owns."""
    return [
        line.strip()
        for line in lines
        if "=" in line and line.partition("=")[0].strip() not in FLAG_OWNED_OVERRIDE_KEYS
    ]


def override_key(overrides: Iterable[str]) -> str | None:
    """A short digest of an ``-O`` set over its parsed values, order-free; ``None`` when empty.

    ``["psnr", "ssim"]`` and ``["psnr","ssim"]`` (or ``yes`` and ``true``) set the same thing,
    so they key the same directory.
    """
    from spectramr.config.overrides import _parse_value

    lines = []
    for line in overrides:
        key, _, value = line.strip().partition("=")
        parsed = _parse_value(value.strip(), key.strip())
        canon = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        lines.append(f"{key.strip()}={canon}")
    if not lines:
        return None
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()[:10]


def reverse_override_from_lines(lines: Iterable[str]) -> tuple[str | None, str | None]:
    """``(mode, observed_input)`` read back from a frozen override list (``--override`` tokens skipped)."""
    found: dict[str, str] = {}
    for line in lines:
        key, _, value = line.partition("=")
        if key.strip() in (REVERSE_MODE_OVERRIDE_KEY, OBSERVED_INPUT_OVERRIDE_KEY):
            found[key.strip()] = value.strip()
    return found.get(REVERSE_MODE_OVERRIDE_KEY), found.get(OBSERVED_INPUT_OVERRIDE_KEY)


def reverse_subdir(mode: str | None, observed_input: str | None = None) -> str | None:
    """The ``inference/`` child a reverse-loop override writes into; ``None`` when not overridden."""
    if mode is None:
        if observed_input is not None:
            raise ValueError("an observed-input override needs the reverse mode it applies to")
        return None
    return REVERSE_SUBDIR_PREFIX + mode + (f"_{observed_input}" if observed_input else "")


def pass_subdir(
    mode: str | None, observed_input: str | None = None, overrides: Iterable[str] = ()
) -> str | None:
    """The ``inference/`` child a pass writes into: reverse key, then ``override_<hash>``."""
    reverse = reverse_subdir(mode, observed_input)
    key = override_key(overrides)
    if key is None:
        return reverse
    return (f"{reverse}_" if reverse else "") + OVERRIDE_SUBDIR_PREFIX + key


def inference_dir(
    run_dir: str | Path,
    mode: str | None = None,
    observed_input: str | None = None,
    overrides: Iterable[str] = (),
) -> Path:
    """``<run_dir>/inference``, or its :func:`pass_subdir` child under a reverse or ``-O`` override."""
    out = Path(run_dir) / INFERENCE_SUBDIR
    sub = pass_subdir(mode, observed_input, overrides)
    return out if sub is None else out / sub


def trained_run_of(run_dir: str | Path) -> Path | None:
    """The arm a (plain, reverse- or override-keyed) inference directory re-grades, else ``None``."""
    run_dir = Path(run_dir)
    if run_dir.name == INFERENCE_SUBDIR:
        return run_dir.parent
    if pass_key_of(run_dir) is not None:
        return run_dir.parent.parent
    return None


def is_keyed_pass_name(name: str) -> bool:
    """Whether ``name`` is an ``inference/`` child a reverse or ``-O`` override writes."""
    return name.startswith((REVERSE_SUBDIR_PREFIX, OVERRIDE_SUBDIR_PREFIX))


def pass_key_of(path: str | Path) -> str | None:
    """The label key of an ``<arm>/inference/<keyed pass>`` directory, else ``None``.

    ``reverse_<k>`` is keyed ``<k>`` (its key before ``-O`` existed); ``override_<h>`` keeps its name.
    """
    path = Path(path)
    if path.parent.name != INFERENCE_SUBDIR or not is_keyed_pass_name(path.name):
        return None
    return path.name.removeprefix(REVERSE_SUBDIR_PREFIX)


def keyed_inference_dirs(run_dir: str | Path) -> dict[str, Path]:
    """Every reverse- or override-keyed pass under ``<run_dir>/inference``, ``{key: dir}`` by key."""
    root = Path(run_dir) / INFERENCE_SUBDIR
    if not root.is_dir():
        return {}
    found = {pass_key_of(p): p for p in root.iterdir() if p.is_dir()}
    return {key: found[key] for key in sorted(k for k in found if k is not None)}


def write_parity(
    run_dir: str | Path, *, ok: bool, reason: str | None, rtol: float, atol: float
) -> Path:
    path = Path(run_dir) / INFERENCE_SUBDIR / PARITY_JSON
    path.write_text(
        json.dumps({"ok": bool(ok), "reason": reason, "rtol": rtol, "atol": atol}, indent=2)
    )
    return path


def read_parity(run_dir: str | Path) -> str:
    """``ok``, ``mismatch`` or ``unchecked`` (no verdict, or one that cannot be read)."""
    try:
        verdict = json.loads((Path(run_dir) / INFERENCE_SUBDIR / PARITY_JSON).read_text())
    except (OSError, ValueError):
        return "unchecked"
    return "ok" if verdict.get("ok") is True else "mismatch"


__all__ = [
    "FINAL_EVAL_JSON",
    "FLAG_OWNED_OVERRIDE_KEYS",
    "INFERENCE_SUBDIR",
    "LEGACY_TIMESTEPS_OVERRIDE_KEY",
    "OBSERVED_INPUT_OVERRIDE_KEY",
    "OVERRIDE_SUBDIR_PREFIX",
    "PARITY_JSON",
    "PE_GAP_RULE_OVERRIDE_KEY",
    "REVERSE_MODE_OVERRIDE_KEY",
    "REVERSE_SUBDIR_PREFIX",
    "SAMPLER_SWEEP_JSON",
    "SWEEP_SUBDIR",
    "TEST_PASS_ONLY_KEY",
    "TEST_SUBDIR",
    "inference_dir",
    "is_keyed_pass_name",
    "keyed_inference_dirs",
    "override_key",
    "pass_key_of",
    "pass_subdir",
    "read_parity",
    "reverse_override_from_lines",
    "reverse_subdir",
    "trained_run_of",
    "user_overrides_from_lines",
    "validation_pass_override",
    "write_parity",
]
