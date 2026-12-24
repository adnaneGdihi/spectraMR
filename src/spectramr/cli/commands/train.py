"""``spectramr train`` and ``spectramr sanity_check``."""

import argparse
from pathlib import Path

from spectramr.cli.val_batches import (
    add_val_batches_argument,
    resolve_val_batches_overrides,
)


def _dispatch_training(args: argparse.Namespace, *, is_sanity_check: bool) -> int:
    """Dispatch to the ``main.py`` training bootstrap WITHOUT a ``sys.argv`` round-trip.

    Historically ``train``/``sanity_check`` rebuilt ``sys.argv`` as a string
    list and re-invoked ``spectramr.main:main()``, which re-parsed everything
    through a *second*, divergent argparse. That dual-parser seam dropped
    flags silently (``--device``/``--seed`` never reached training; ``--debug``
    errored because ``main.py``'s train parser doesn't define it) and forced
    the two parsers to be hand-synced.

    We now call ``main``'s command functions directly with the already-parsed
    ``args``. Importing ``spectramr.main`` still runs its load-bearing
    import-time setup (cache root, thread isolation, ``PYTORCH_CUDA_ALLOC_CONF``
    — all set *before* ``import torch``), so that ordering is preserved; we
    just skip the redundant re-parse. ``main.__common_train_setup`` reads
    ``args.{config, device, dry_run, override, seed, resume}``.
    """
    # Normalize the attribute surface the main.py bootstrap expects, so a
    # missing optional flag is a documented default, never an AttributeError.
    args.dry_run = bool(getattr(args, "dry_run", False))
    args.device = getattr(args, "device", None)
    args.seed = getattr(args, "seed", None)
    args.override = getattr(args, "override", None)
    args.resume = getattr(args, "resume", None)
    args.validate_only = bool(getattr(args, "validate_only", False))
    _refuse_frozen_config_outside_regrade(args)
    # `--val-batches` is sugar for an override, resolved here rather than in each
    # subparser so `train` and `sanity_check` cannot drift apart on it.
    args.override = resolve_val_batches_overrides(args.override, getattr(args, "val_batches", None))

    from spectramr.main import sanity_check_command, train_command

    if is_sanity_check:
        sanity_check_command(args)
    else:
        train_command(args)
    # train_command / sanity_check_command call sys.exit(1) on pipeline
    # failure; reaching here means success.
    return 0


def _refuse_frozen_config_outside_regrade(args: argparse.Namespace) -> None:
    if getattr(args, "frozen_config", False) and not getattr(args, "validate_only", False):
        raise SystemExit(
            "--frozen-config re-grades a checkpoint: it needs --validate-only and a --resume path."
        )


def train(args: argparse.Namespace) -> int:
    """Run training pipeline."""
    return _dispatch_training(args, is_sanity_check=False)


def sanity_check(args: argparse.Namespace) -> int:
    """Run sanity check pipeline."""
    return _dispatch_training(args, is_sanity_check=True)


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Train command
    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument(
        "--config", "-c", type=Path, required=True, help="Path to config YAML"
    )
    train_parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    # Accept both spellings: --dry-run (argparse maps the hyphen to dry_run)
    # and the legacy --dry_run, so neither the docs nor old scripts break.
    train_parser.add_argument(
        "--dry-run",
        "--dry_run",
        dest="dry_run",
        action="store_true",
        help="Validate config without training",
    )
    train_parser.add_argument(
        "--device",
        "-d",
        default=None,
        help="Device (cuda/cpu/auto). If unset, uses the config's device (training.device, then run.device).",
    )
    train_parser.add_argument(
        "--seed", type=int, default=None, help="Random seed (default: from config)"
    )
    train_parser.add_argument(
        "--override",
        "-O",
        action="append",
        metavar="KEY=VALUE",
        help="Override config values (e.g., -O validation.schedule.interval_steps=100)",
    )
    train_parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help=(
            "Resume from checkpoint: a path, 'auto' (latest; raises if none), "
            "or 'if-present' (latest, else start fresh — the wall-clock chain spelling)."
        ),
    )
    train_parser.add_argument(
        "--allow-status",
        type=str,
        default=None,
        metavar="STATUS",
        help=(
            "Launch an arm whose metadata.status is needs_implementation, inert or "
            "blocked anyway, as a wiring / smoke exercise. Must name the exact status; "
            "it is stamped into provenance. Without it such an arm refuses to launch."
        ),
    )
    train_parser.add_argument(
        "--validate-only",
        dest="validate_only",
        action="store_true",
        help=(
            "Run ONE validation pass on the weights --resume (or model.checkpoint_path) "
            "loads, write it to the run's validation CSVs, and exit without an optimizer "
            "step. Refuses to run without weights to grade, unless the model declares "
            "itself parameter-free (a classical solver), which is graded as is."
        ),
    )
    train_parser.add_argument(
        "--frozen-config",
        dest="frozen_config",
        action="store_true",
        help=(
            "Re-grade: build the settings from the resolved_config.json the run beside "
            "--resume wrote at train time, not from --config. Needs --validate-only; a "
            "missing artifact refuses the run."
        ),
    )
    add_val_batches_argument(train_parser)
    train_parser.set_defaults(func=train)

    # Sanity check command
    sanity_parser = subparsers.add_parser(
        "sanity_check", help="Run sanity check (overfit single batch)"
    )
    sanity_parser.add_argument(
        "--config", "-c", type=Path, required=True, help="Path to config YAML"
    )
    sanity_parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    sanity_parser.add_argument(
        "--dry-run",
        "--dry_run",
        dest="dry_run",
        action="store_true",
        help="Validate config without training",
    )
    sanity_parser.add_argument(
        "--device",
        "-d",
        default=None,
        help="Device (cuda/cpu/auto). If unset, uses the config's device (training.device, then run.device).",
    )
    sanity_parser.add_argument(
        "--seed", type=int, default=None, help="Random seed (default: from config)"
    )
    sanity_parser.add_argument(
        "--override",
        "-O",
        action="append",
        metavar="KEY=VALUE",
        help="Override config values (e.g., -O validation.schedule.interval_steps=100)",
    )
    sanity_parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help=(
            "Resume from checkpoint: a path, 'auto' (latest; raises if none), "
            "or 'if-present' (latest, else start fresh — the wall-clock chain spelling)."
        ),
    )
    add_val_batches_argument(sanity_parser)
    sanity_parser.set_defaults(func=sanity_check)
