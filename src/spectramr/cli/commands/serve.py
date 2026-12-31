"""``spectramr serve``."""

import argparse
import logging
from pathlib import Path

from spectramr.cli.adaptation_flags import (
    ADAPTATION_FLAGS,
    adaptation_from_args,
    add_adaptation_flags,
)
from spectramr.cli.flag_refusal import refuse_flags

logger = logging.getLogger(__name__)


def serve(args: argparse.Namespace) -> int:
    """Run an MRD streaming server over a checkpoint or a zero-filled reconstruction."""
    if sum(x is not None for x in (args.model, args.chain, args.reconstruction)) != 1:
        logger.error("serve takes --model, --chain or --reconstruction, one of the three")
        return 2
    if args.model is None:
        refuse_flags(args, "--chain" if args.chain else "--reconstruction", ADAPTATION_FLAGS)
    of_a_model = (
        args.contrast,
        args.readout_axis,
        args.readout_oversampling,
        args.save_sessions,
    )
    if args.model is None and any((args.config, args.from_yaml)):
        logger.error("--config and --from-yaml describe a --model")
        return 2
    if args.reconstruction is not None and any((*of_a_model, args.work_dir)):
        logger.error(
            "--contrast, --readout-*, --save-sessions and --work-dir need a --model or a --chain"
        )
        return 2

    from spectramr.cli.commands._shared import _resolve_device

    keep = None
    if args.reconstruction is not None:
        device = _resolve_device(args.device, pipeline="infer")
        from spectramr.pipelines import serve as pipeline

        reconstruct = pipeline.zero_filled(device)
        comment = f"reconstruction={args.reconstruction}"
    else:
        chain, adaptation = None, adaptation_from_args(args)
        from spectramr.main import begin_inference_run

        if args.chain is not None:
            from spectramr.pipelines.infer_chain import begin_chain_run

            settings, device, chain = begin_chain_run(
                args.chain, args.device, begin_inference_run, pipeline="predict"
            )
            first = chain.first.declared
            model, config, from_yaml = first.checkpoint, first.config, first.from_yaml
        else:
            model, config, from_yaml = args.model, args.config, args.from_yaml
            settings, device = begin_inference_run(
                config,
                args.device,
                pipeline="predict",
                checkpoint_path=model,
                from_yaml=from_yaml,
            )
        from spectramr.data.incoming_sessions import IncomingSessions
        from spectramr.data.scan_import.settings import settled_oversampling, settled_readout_axis
        from spectramr.pipelines import serve as pipeline

        axis = settled_readout_axis(settings, args.readout_axis, "--readout-axis")
        oversampling = settled_oversampling(
            settings, args.readout_oversampling, "--readout-oversampling"
        )
        reconstruct = pipeline.checkpoint(
            settings,
            model,
            device,
            config_path=config,
            from_yaml=from_yaml,
            contrast=args.contrast,
            axis=axis,
            oversampling=oversampling,
            work_dir=args.work_dir,
            adaptation=adaptation,
            chain=chain,
        )
        if args.save_sessions is not None:
            name = pipeline.served_contrast(settings, args.contrast)
            keep = IncomingSessions(args.save_sessions, name, axis, oversampling)
        steps = "" if adaptation is None else f"adapted={adaptation.objective} "
        what = f"checkpoint={model.name}" if chain is None else f"chain={args.chain.name}"
        comment = (
            f"{what} {steps}model={settings.model.model_type} readout_axis={axis} "
            f"readout_oversampling={oversampling or 'unset'}"
        )
    try:
        failed = pipeline.serve(
            reconstruct,
            f"{comment} device={device}",
            host=args.host,
            port=args.port,
            allow_remote=args.allow_remote,
            max_sessions=args.max_sessions,
            keep=keep,
        )
    except KeyboardInterrupt:
        return 0
    return 1 if failed else 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "serve",
        help="Reconstruct MRD (ISMRMRD) streams from a scanner-side client; research use only",
        description=(
            "The MRD protocol has no authentication or encryption: keep the server on "
            "127.0.0.1 unless the network is isolated. Research software, not for clinical use."
        ),
    )
    parser.add_argument("--model", "-m", type=Path, default=None, help="Checkpoint to serve")
    parser.add_argument(
        "--chain", type=Path, default=None, help="YAML of an ordered chain of trained stages"
    )
    parser.add_argument("--config", "-c", type=Path, default=None, help="YAML of the checkpoint")
    parser.add_argument("--from-yaml", action="store_true", help="As for predict")
    parser.add_argument(
        "--reconstruction",
        choices=["zero_filled"],
        default=None,
        help="Serve a classical reconstruction instead of a checkpoint",
    )
    parser.add_argument("--contrast", default=None, help="Which of the arm's contrasts arrives")
    parser.add_argument(
        "--readout-axis",
        choices=["first", "last"],
        default=None,
        help="Readout axis of the arm's k-space; needed when the arm declares no "
        "data.acquisition.phase_encode_axis",
    )
    parser.add_argument(
        "--readout-oversampling",
        choices=["remove", "keep"],
        default=None,
        help="Needed for a scan whose readout is encoded larger than reconstructed: 'remove' for "
        "an arm trained on images cropped to the recon matrix or files without oversampling, "
        "'keep' for one trained on raw fastMRI files",
    )
    add_adaptation_flags(parser)
    parser.add_argument(
        "--save-sessions",
        type=Path,
        default=None,
        metavar="DIR",
        help="Keep the k-space of every session served in DIR, as session files for later training "
        "(data.mixed.session_files). Patient data; off by default, and no weight is ever updated.",
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="For per-session files")
    parser.add_argument("--device", default=None, help="Device (cuda/cpu/auto)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9002)
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Permit a non-loopback --host; anyone who reaches the port can use it",
    )
    parser.add_argument("--max-sessions", type=int, default=None, help="Exit after this many")
    parser.set_defaults(func=serve)
