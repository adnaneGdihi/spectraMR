"""``spectramr profile`` — run a pipeline verb under Scalene.

Scalene is a *whole-process* sampling profiler: it is launched as
``scalene run <script.py> --- <args>`` and its ``scalene_profiler.start()`` /
``stop()`` API is inert unless the process is already running under Scalene. So
this verb is a **subprocess wrapper**, not loop instrumentation — which is also
the only shape non-negotiable 9 permits, since a hook inside the training loop
would be exactly the per-step overhead that rule forbids.

Two mechanisms carry the "profile the training loop / the validation loop"
intent without touching the loop: ``--target`` chooses which verb actually
*runs*, and ``--focus`` narrows what Scalene *reports*. Both vocabularies, and
the argv they produce, live in :mod:`spectramr.cli.profile_command`; the artifact
layout lives in :mod:`spectramr.cli.profile_paths`.

Everything a run produces — the profile, the manifest, the child's log, and the
profiled run's own checkpoints/logs/metrics — is written under
``<arm run dir>/profile/<run_id>/`` (``experiments/results/<experiment>``, or the
``--output-dir`` a campaign passes), never *at* the arm's own
results directory, which a profiling run must not overwrite (see
:class:`~spectramr.cli.profile_paths.ProfilePaths`). Checks that refuse a run
before Scalene starts live in :mod:`spectramr.cli.profile_preflight`.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from spectramr.cli.profile_backends import (
    TORCH_SUMMARY_FILE,
    cuda_visible,
    select_backend,
    stamp_backend,
    torch_window,
)
from spectramr.cli.profile_child import (
    DEFAULT_TIMEOUT_MIN,
    _diagnose,
    _run_child,
)
from spectramr.cli.profile_command import (
    DEFAULT_PROFILE_ITERATIONS,
    DEFAULT_PROFILE_VAL_BATCHES,
    FOCUS_PRESETS,
    PROFILE_CHILD_OVERRIDES,
    PROFILE_MODES,
    require_scalene,
)
from spectramr.cli.profile_outputs import _build_argv, _split_phases, _write_hotspots
from spectramr.cli.profile_paths import (
    build_profile_manifest,
    resolve_experiment_name,
    resolve_profile_paths,
)
from spectramr.cli.profile_preflight import run_preflight, single_process_overrides

logger = logging.getLogger(__name__)

#: Targets whose child is redirected with ``--override`` AND that actually run a
#: training-time validation loop, i.e. the ones ``--val-batches`` can act on.
#: ``infer`` is redirected with ``--output`` and runs no validation loop, so the
#: override would have nothing to act on; :func:`profile` raises rather than
#: dropping it, because a silently ignored knob reads as an applied one (#3).
_VAL_BATCH_TARGETS = frozenset({"train", "sanity_check"})

#: The one crash signature (``profile_diagnostics.KNOWN_FAILURES``) that is
#: timing-dependent rather than deterministic, so the only one worth a rerun.
_INTERMITTENT_CRASH = "scalene_torch_profiler_segfault"
MAX_INTERMITTENT_RETRIES = 1


def _load_arm(config_path: Path) -> Any:
    """Load the arm through the real loader, once.

    Deliberately not a raw ``yaml.safe_load``: the schema's defaults and
    validators are what the *child* will see, so re-parsing the YAML here would
    make this a second resolver free to disagree with the run it is profiling
    (non-negotiable 17). Loaded once and threaded to all three consumers — the
    declared ``output_dir`` and both pre-flight checks — for the same reason.
    """
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.from_yaml(str(config_path))


def _write_manifest(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")



def profile(args: argparse.Namespace) -> int:
    """``spectramr profile`` entry point."""
    # Argument validation first: a bad flag combination is the operator's to fix
    # and is true regardless of whether scalene happens to be installed here.
    if args.val_batches is not None and args.target not in _VAL_BATCH_TARGETS:
        raise ValueError(
            f"--val-batches is meaningless for --target {args.target}: it caps "
            f"the training-time validation loop, which that target does not run. "
            f"Valid with: {', '.join(sorted(_VAL_BATCH_TARGETS))}."
        )

    if args.iterations is not None and args.target not in _VAL_BATCH_TARGETS:
        raise ValueError(
            f"--iterations is meaningless for --target {args.target}: it caps "
            f"training.max_iterations, which that target does not run. "
            f"Valid with: {', '.join(sorted(_VAL_BATCH_TARGETS))}."
        )
    if args.iterations is None and args.target in _VAL_BATCH_TARGETS:
        args.iterations = DEFAULT_PROFILE_ITERATIONS
    if args.val_batches is None and args.target in _VAL_BATCH_TARGETS:
        args.val_batches = DEFAULT_PROFILE_VAL_BATCHES
    if args.iterations is not None and args.iterations < 1:
        raise ValueError(f"--iterations must be >= 1, got {args.iterations}.")

    timeout_min = getattr(args, "timeout_min", DEFAULT_TIMEOUT_MIN)
    if timeout_min < 0:
        raise ValueError(f"--timeout-min must be >= 0 (0 disables the cap), got {timeout_min}.")
    timeout_s = timeout_min * 60 or None

    import importlib.util

    scalene_installed = importlib.util.find_spec("scalene") is not None
    choice = select_backend(
        args.backend,
        mode_flags=PROFILE_MODES[args.mode],
        cuda_available=cuda_visible(),
        scalene_available=scalene_installed,
    )
    logger.info("Profiler backend: %s (%s)", choice.applied, choice.reason)
    scalene_version: str | None = None
    if choice.applied == "scalene":
        if args.dry_run:
            if not scalene_installed:
                logger.warning(
                    "scalene is not installed — the printed command cannot be run "
                    "here. Install it with: pip install -e '.[profile]'"
                )
        else:
            scalene_version = require_scalene()

    started_at = datetime.now().astimezone()
    settings = _load_arm(args.config)
    parallel_off = (
        single_process_overrides(settings) if getattr(args, "single_process", False) else []
    )
    if parallel_off:
        logger.warning(
            "--single-process: profiling with parallel.strategy=none instead of the "
            "arm's %r; the optimizer path measured is a plain single rank.",
            settings.parallel.strategy,
        )
        args.extra = [*parallel_off, *(args.extra or [])]
    # Before the run directory is resolved: a refusal leaves nothing behind.
    run_preflight(args, settings)
    declared = getattr(settings.training, "output_dir", None)
    output_dir = getattr(args, "output_dir", None)
    if output_dir is not None and args.experiment:
        raise ValueError("--output-dir and --experiment both place the profile; pass one.")
    experiment = (
        output_dir.name
        if output_dir is not None
        else resolve_experiment_name(declared, explicit=args.experiment, config_path=args.config)
    )

    from spectramr.infrastructure.logging.provenance import git_provenance, make_run_id

    # The arm is part of the id: arms of one cohort share <experiment>, and array
    # tasks starting in the same second otherwise wrote into one directory.
    run_id = make_run_id(
        f"{Path(args.config).stem}-{args.target}-{args.mode}-{args.focus}",
        started_at,
        git_provenance().get("sha_short"),
    )
    root = None if output_dir is None else output_dir.parent
    paths = resolve_profile_paths(experiment, run_id, results_root=root)
    argv = _build_argv(args, choice, paths)

    if args.dry_run:
        logger.info("Would profile into %s", paths.profile_dir)
        print(" ".join(argv))
        return 0

    paths.mkdirs()
    manifest = build_profile_manifest(
        paths=paths,
        run_id=run_id,
        started_at=started_at,
        target=args.target,
        mode=args.mode,
        focus=args.focus,
        mode_flags=PROFILE_MODES[args.mode],
        focus_filters=FOCUS_PRESETS[args.focus],
        config_path=args.config,
        declared_output_dir=declared,
        device=args.device,
        iterations=args.iterations,
        argv=argv,
        scalene_version=scalene_version,
    )
    manifest["modes"]["timeout_min"] = timeout_min
    stamp_backend(
        manifest,
        choice,
        window=torch_window(args.iterations) if choice.applied == "torch" else None,
    )
    manifest["modes"]["val_batches"] = args.val_batches
    manifest["modes"]["output_dir"] = None if output_dir is None else str(output_dir)
    manifest["modes"]["single_process"] = parallel_off[1::2]
    manifest["modes"]["child_overrides"] = (
        list(PROFILE_CHILD_OVERRIDES) if args.target in _VAL_BATCH_TARGETS else []
    )
    # Written BEFORE the run: a profiled arm can take hours and be killed by the
    # scheduler, and a directory whose modes are unrecoverable is not evidence.
    _write_manifest(paths.manifest, manifest)

    logger.info("Profiling '%s' -> %s", args.target, paths.profile_dir)
    logger.info("Run outputs (throwaway) -> %s", paths.child_run_dir)
    deadline = time.monotonic() + timeout_s if timeout_s else None
    exit_code = _run_child(argv, paths.log, timeout_s=timeout_s)
    diagnosis = _diagnose(exit_code, paths.log, timeout_min)
    retries = 0
    # Scalene's torch profiler crashes intermittently under --gpu; a rerun of the
    # same command usually lands, which an unattended array cannot do by hand.
    while (
        diagnosis is not None
        and diagnosis.get("signature") == _INTERMITTENT_CRASH
        and retries < MAX_INTERMITTENT_RETRIES
    ):
        # --timeout-min caps the whole profile, retries included.
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            break
        retries += 1
        logger.warning("Known intermittent crash; rerunning (%d/%d).", retries, MAX_INTERMITTENT_RETRIES)
        exit_code = _run_child(argv, paths.log, timeout_s=remaining)
        diagnosis = _diagnose(exit_code, paths.log, timeout_min)

    artifact = paths.profile_dir / TORCH_SUMMARY_FILE if choice.applied == "torch" else paths.outfile
    manifest["outcome"] = {
        "exit_code": exit_code,
        "duration_s": round((datetime.now().astimezone() - started_at).total_seconds(), 3),
        "outfile_written": artifact.exists(),
        "retries": retries,
        "diagnosis": diagnosis,
    }
    _write_manifest(paths.manifest, manifest)

    if not artifact.exists():
        if exit_code != 0:
            return exit_code
        # Green child, no profile: the failure mode --program-path exists to
        # prevent. Loud and non-zero, because the run's whole cost is already
        # paid and a silent success here reads as "nothing was slow".
        logger.error(
            "Run succeeded but the %s backend wrote no profile to %s. "
            "Re-run with --focus all to widen the reporting scope.",
            choice.applied,
            artifact,
        )
        return 1
    # A child that died after Scalene wrote its profile (a late crash, a failed
    # final eval) still measured the loop; deriving the reports is what makes
    # that profile readable, so it must not depend on the exit code.
    logger.info("Profile:  %s", artifact)
    if choice.applied == "torch":
        # stamp_backend recorded phase_split and hotspots as unavailable, with the reason.
        _write_manifest(paths.manifest, manifest)
        logger.info("Manifest: %s", paths.manifest)
        return exit_code
    if args.no_phase_split:
        manifest["phase_split"] = {"status": "disabled", "reason": "--no-phase-split"}
    else:
        logger.info("CPU share by phase:")
        manifest["phase_split"] = _split_phases(paths)
    manifest["hotspots"] = _write_hotspots(paths)
    _write_manifest(paths.manifest, manifest)
    logger.info("Manifest: %s", paths.manifest)
    return exit_code

__all__ = ["profile"]
