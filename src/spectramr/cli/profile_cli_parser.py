"""The ``profile`` verb's argparse surface, split from :mod:`spectramr.cli.profile_cli`."""

from __future__ import annotations

import argparse
from pathlib import Path

from spectramr.cli.profile_backends import BACKEND_CHOICES, TORCH_MIN_ITERATIONS
from spectramr.cli.profile_child import DEFAULT_TIMEOUT_MIN
from spectramr.cli.profile_cli import profile
from spectramr.cli.profile_command import (
    DEFAULT_PROFILE_ITERATIONS,
    DEFAULT_PROFILE_VAL_BATCHES,
    FOCUS_PRESETS,
    PROFILE_MODES,
    PROFILE_TARGETS,
)
from spectramr.cli.val_batches import VAL_BATCHES_OVERRIDE_KEY


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``profile`` verb on the top-level CLI parser."""
    parser = subparsers.add_parser(
        "profile",
        help="Profile a pipeline verb with Scalene (CPU/GPU/memory); the "
        "profile and the run's own outputs land under <arm run dir>/profile/<run_id>/.",
    )
    parser.add_argument(
        "--config", "-c", type=Path, required=True, help="Path to the arm's config YAML"
    )
    parser.add_argument(
        "--timeout-min",
        type=float,
        default=DEFAULT_TIMEOUT_MIN,
        help=f"Stop the profiled child after this many minutes (default {DEFAULT_TIMEOUT_MIN}; "
        "0 = no cap). The child is interrupted so Scalene can write a partial profile.",
    )
    parser.add_argument(
        "--target",
        default="train",
        choices=PROFILE_TARGETS,
        help="Which pipeline verb to run under the profiler (default: train).",
    )
    parser.add_argument(
        "--mode",
        default="full",
        choices=tuple(PROFILE_MODES),
        help="What Scalene samples. 'full' = CPU+GPU+memory (default); "
        "'cpu-only' is the fastest. Note cpu+gpu excludes memory and vice "
        "versa — Scalene's flags narrow the set, they do not add to it.",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=BACKEND_CHOICES,
        help="Which profiler runs. 'auto' (default) uses torch.profiler instead of Scalene when "
        "the mode would sample the GPU through Scalene (12-25x slower, crashes intermittently) "
        "or Scalene is not installed, and says why. 'torch' records GPU kernel time only: no "
        "phase split, no hotspots.json, needs CUDA and --iterations >= "
        f"{TORCH_MIN_ITERATIONS}. 'scalene' forces Scalene.",
    )
    parser.add_argument(
        "--focus",
        default="all",
        choices=tuple(FOCUS_PRESETS),
        help="Narrow the REPORT to a set of FILES (Scalene --profile-only). "
        "This does NOT separate training from validation — they share their "
        "callees, so use the automatic phases/ split for that.",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Override the <experiment> path of experiments/results/<experiment>/profile. "
        "Defaults to the one implied by the config's training.output_dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="The arm's run directory; the profile is filed under <output-dir>/profile/ "
        "(`campaign profile` passes <campaign>/<arm>).",
    )
    parser.add_argument(
        "--device",
        "-d",
        default=None,
        help="Device for the PROFILED RUN (cuda/cpu/auto), passed through to the "
        "target verb. Unrelated to --mode, which is the profiler's own scope.",
    )
    parser.add_argument(
        "--val-batches",
        type=int,
        default=None,
        metavar="N",
        help="Cap the validation loop at N batches for this run (--val-batches 8 "
        f"applies -O {VAL_BATCHES_OVERRIDE_KEY}=8), so a slow validation pass "
        "does not dominate a profile aimed at training. Default "
        f"{DEFAULT_PROFILE_VAL_BATCHES} for train/sanity_check, because --iterations does "
        "not shorten validation. To skip validation "
        "outright, pass -O validation.enabled=false instead.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        metavar="N",
        help="Cap the profiled run at N training iterations "
        f"(default {DEFAULT_PROFILE_ITERATIONS} for train/sanity_check). A cap, not "
        "a forced value: an arm declaring fewer is not inflated. The validation "
        "interval is shrunk with it so one validation pass still runs.",
    )
    parser.add_argument(
        "--single-process",
        action="store_true",
        help="Profile a ddp/fsdp/deepspeed arm as one plain rank (parallel.strategy=none "
        "and its sub-block disabled), recorded in the manifest. A no-op for arms that "
        "need no process group, so it is safe on a whole folder.",
    )
    parser.add_argument(
        "--no-phase-split",
        action="store_true",
        help="Skip writing the per-phase train/validation reports under phases/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the scalene command that would run, without executing it.",
    )
    parser.add_argument(
        "extra",
        nargs="*",
        help="Passthrough args for the target verb after a '--' separator "
        "(e.g. ... -- --checkpoint best.safetensors --input data/test/ for infer).",
    )
    parser.set_defaults(func=profile)


__all__ = ["attach_subparsers"]
