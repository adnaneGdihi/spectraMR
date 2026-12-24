"""``spectramr train-distributed``: DDP training launched under ``torchrun``."""

import argparse
import logging

from spectramr.cli.commands.train import _refuse_frozen_config_outside_regrade

logger = logging.getLogger(__name__)


def train_distributed(args: argparse.Namespace) -> int:
    """DDP training entry point (launch via ``torchrun ... -m spectramr.cli``)."""
    # Importing main first runs its load-bearing import-time env setup
    # (cache root, thread isolation, CUDA alloc — before ``import torch``).
    import spectramr.main  # noqa: F401  (side-effect import)
    from spectramr.pipelines.distributed import run_distributed_training
    from spectramr.pipelines.result_status import failure_reason

    _refuse_frozen_config_outside_regrade(args)
    result = run_distributed_training(
        config_path=args.config,
        backend=args.backend,
        resume_path=args.resume,
        overrides=args.override,
        validate_only=bool(getattr(args, "validate_only", False)),
        frozen_config=bool(getattr(args, "frozen_config", False)),
    )
    # The pipeline reports most failures by RETURNING success=False, not by raising, so return
    # nonzero here: otherwise a resume with no checkpoint or a pipeline that refused to build exits
    # 0 under torchrun and a Slurm script reports "Training completed". `spectramr train` applies
    # the same rule.
    reason = failure_reason(result)
    if reason is not None:
        logger.error("Distributed training pipeline reported failure: %s", reason)
        return 1
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Train-distributed command (DDP via torchrun)
    dist_parser = subparsers.add_parser(
        "train-distributed",
        help="DDP training (launch via: torchrun --nproc_per_node=N -m spectramr.cli train-distributed ...)",
    )
    dist_parser.add_argument("--config", "-c", type=str, required=True, help="Path to config YAML")
    dist_parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint (path, 'auto', or 'if-present')",
    )
    dist_parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["nccl", "gloo", "mpi"],
        help="Override parallel.backend. Default None (NOT 'nccl') on purpose: "
        "a concrete default made 'the user asked for nccl' indistinguishable "
        "from 'argparse filled it in', so the YAML value could never win.",
    )
    dist_parser.add_argument(
        "--override",
        "-O",
        action="append",
        metavar="KEY=VALUE",
        help="Override config values",
    )
    dist_parser.add_argument(
        "--validate-only",
        dest="validate_only",
        action="store_true",
        help=(
            "Run ONE validation pass on the weights --resume loads and exit without an "
            "optimizer step; the sharded arms (deepspeed) re-score a checkpoint this way."
        ),
    )
    dist_parser.add_argument(
        "--frozen-config",
        dest="frozen_config",
        action="store_true",
        help=(
            "Re-grade: build the settings from the resolved_config.json the run beside "
            "--resume wrote at train time, not from --config. Needs --validate-only; a "
            "missing artifact refuses the run."
        ),
    )
    dist_parser.set_defaults(func=train_distributed)
