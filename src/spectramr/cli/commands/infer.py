"""``spectramr infer``."""

import argparse
from pathlib import Path

from spectramr.cli.adaptation_flags import (
    ADAPTATION_FLAGS,
    adaptation_from_args,
    add_adaptation_flags,
)
from spectramr.cli.adapter_bank_flags import (
    ADAPTER_BANK_FLAGS,
    adapter_bank_from_args,
    add_adapter_bank_flags,
)
from spectramr.cli.commands.infer_regrade import _infer_calibrate_residual, _infer_test_split
from spectramr.cli.flag_refusal import refuse_flags
from spectramr.cli.inference_dispatch import (
    add_calibrate_residual_flag,
    add_inference_override_flag,
    add_legacy_timesteps_flag,
    add_pe_gap_rule_flag,
    add_with_validation_flag,
)
from spectramr.cli.inference_dispatch_reverse import add_reverse_override_flags

#: What a re-grade of an arm's own test or validation pass does not read.
_OF_A_FORWARD = (*ADAPTATION_FLAGS, *ADAPTER_BANK_FLAGS, "chain")


def infer(args: argparse.Namespace) -> int:
    """Run inference via the SSOT inference pipeline (delegates to main.py)."""
    if getattr(args, "calibrate_residual", False):
        refuse_flags(args, "--calibrate-residual", _OF_A_FORWARD)
        return _infer_calibrate_residual(args)
    if getattr(args, "test_split", False):
        refuse_flags(args, "--test-split", _OF_A_FORWARD)
        return _infer_test_split(args)
    if getattr(args, "override", None):
        raise SystemExit(
            "infer: -O applies to a --test-split re-grade only; plain infer reads none."
        )
    if getattr(args, "with_validation", False):
        raise SystemExit("infer: --with-validation applies to a --test-split re-grade only.")
    args.output = getattr(args, "output", None)
    if getattr(args, "chain", None) is not None:
        return _infer_chain(args)
    args.adaptation_config = adaptation_from_args(args)
    args.adapter_bank_config = adapter_bank_from_args(args)
    from spectramr.main import infer_command

    infer_command(args)
    return 0


def _infer_chain(args: argparse.Namespace) -> int:
    """``--chain``: the settings, checkpoints and adaptations are the chain file's."""
    refuse_flags(
        args,
        "--chain",
        (
            *ADAPTATION_FLAGS, *ADAPTER_BANK_FLAGS, "config", "from_yaml", "pe_gap_rule",
            "legacy_checkpoint_timesteps", "reverse_mode", "reverse_observed_input",
        ),
    )  # fmt: skip
    from spectramr.main import begin_inference_run
    from spectramr.pipelines import run_inference_pipeline
    from spectramr.pipelines.infer_chain import begin_chain_run

    settings, device, chain = begin_chain_run(
        args.chain, args.device, begin_inference_run, pipeline="infer"
    )
    first = chain.first.declared
    run_inference_pipeline(
        config_path=first.config,
        checkpoint_path=first.checkpoint,
        input_path=args.input,
        output_path=args.output,
        device=str(device),
        from_yaml=first.from_yaml,
        settings=settings,
        chain=chain,
    )
    return 0


class _RemovedManifestTestSplit(argparse.Action):
    """Refuses the removed flag: it chose a test set the config-owned partition never agreed to."""

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(
            "--from-manifest-test-split is removed: it selected the manifest's split_hint=='test' "
            "records, not the test set the arm was trained without. Use `infer --test-split` "
            "(the campaign test pass, `spectramr campaign infer`)."
        )


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Infer command (SSOT inference pipeline; config = training YAML)
    infer_parser = subparsers.add_parser(
        "infer", help="Run inference using a trained model (run_inference_pipeline)"
    )
    source = infer_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", "-ckpt", type=Path, help="Model checkpoint")
    source.add_argument(
        "--chain",
        type=Path,
        default=None,
        help="YAML of an ordered chain of trained stages, the output of one the input of the next",
    )
    infer_parser.add_argument(
        "--input",
        "-i",
        type=Path,
        help="Input image, session file or directory (omit only with --test-split)",
    )
    infer_parser.add_argument("--output", "-o", type=Path, help="Output directory")
    infer_parser.add_argument(
        "--device",
        default=None,
        help="Device (cuda/cpu/auto). If unset, uses the config's device (training.device, then run.device).",
    )
    infer_parser.add_argument(
        "--from-manifest-test-split",
        action=_RemovedManifestTestSplit,
        nargs=0,
        help=argparse.SUPPRESS,
    )
    infer_parser.add_argument(
        "--test-split",
        action="store_true",
        help=(
            "Score the arm's held-out test set (data.source.test_index_path) on --checkpoint "
            "and write test/final_eval.json under the run; the route for test_pass: infer arms."
        ),
    )
    infer_parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help=(
            "Training YAML that produced the checkpoint. Optional when the checkpoint's "
            "run directory holds resolved_config.json, which wins unless --from-yaml is set."
        ),
    )
    infer_parser.add_argument(
        "--from-yaml",
        action="store_true",
        help="Read the settings from --config even when resolved_config.json exists beside the checkpoint.",
    )
    add_legacy_timesteps_flag(infer_parser, "the checkpoint")
    add_pe_gap_rule_flag(infer_parser, "the checkpoint's model")
    add_reverse_override_flags(infer_parser, "the checkpoint")
    add_inference_override_flag(infer_parser, "the --test-split or --calibrate-residual checkpoint")
    add_calibrate_residual_flag(infer_parser, "--checkpoint")
    add_with_validation_flag(infer_parser)
    add_adapter_bank_flags(infer_parser)
    add_adaptation_flags(infer_parser)
    infer_parser.set_defaults(func=infer)
