"""``spectramr predict``."""

import argparse
import logging
from pathlib import Path

from spectramr.cli.inference_dispatch import (
    add_legacy_timesteps_flag,
    add_pe_gap_rule_flag,
)
from spectramr.cli.inference_dispatch_reverse import add_reverse_override_flags

logger = logging.getLogger(__name__)


def predict(args: argparse.Namespace) -> int:
    """Run inference via the SSOT ``run_inference_pipeline``.

    This routes to the SAME entry point as ``infer``, through the same *preamble*
    (``main.begin_inference_run``: execution ledger, seed, determinism policy,
    accelerator resolution) under ``torch.no_grad()``. The architecture is built
    from the settings (config-as-SSOT, CLAUDE.md #1/#7), never from a pickled
    ``nn.Module``, and the device resolves through the accelerated-run contract
    (non-negotiable 9b).

    The settings come from the run's own ``resolved_config.json`` beside
    ``--model`` when it exists (its declared block re-validates to what the
    training run resolved, #1379), else from ``--config``; ``--from-yaml``
    forces the YAML. Neither present: fail loud with guidance rather than guess
    (pitfall #9).
    """
    config = getattr(args, "config", None)
    from_yaml = bool(getattr(args, "from_yaml", False))
    if config is None:
        from spectramr.infrastructure.validation.resolved_config_artifact import (
            resolved_config_beside,
        )

        if from_yaml or resolved_config_beside(getattr(args, "model", None)) is None:
            logger.error(
                "predict requires --config <training.yaml> (the SSOT that produced the "
                "checkpoint) unless the checkpoint's run directory holds resolved_config.json, "
                "which predict then rebuilds the settings from (#1379). E.g. `spectramr predict "
                "--config run.yaml --model best.safetensors --input data/`."
            )
            return 2

    # ``import spectramr.main`` also applies the pre-``import torch`` environment
    # setup (cache root, thread isolation, CUDA alloc) that every other verb in
    # this module relies on.
    import torch

    from spectramr.main import begin_inference_run
    from spectramr.pipelines.infer import run_inference_pipeline

    # No ``or "cuda"``: the device is whatever the 9b resolver returns for the
    # requested string (``None`` -> auto), and a heavy pipeline that cannot get
    # an accelerator raises instead of quietly scoring on CPU.
    settings, device = begin_inference_run(
        config,
        getattr(args, "device", None),
        pipeline="predict",
        checkpoint_path=args.model,
        from_yaml=from_yaml,
        legacy_checkpoint_timesteps=getattr(args, "legacy_checkpoint_timesteps", None),
        pe_gap_rule=getattr(args, "pe_gap_rule", None),
        reverse_mode=getattr(args, "reverse_mode", None),
        reverse_observed_input=getattr(args, "reverse_observed_input", None),
    )

    logger.info(f"Loading model from: {args.model}")
    logger.info(f"Input: {args.input}  Output: {args.output}  Config: {config}")

    try:
        with torch.no_grad():
            result = run_inference_pipeline(
                config_path=config,
                checkpoint_path=args.model,
                input_path=args.input,
                output_path=args.output,
                device=str(device),
                from_yaml=from_yaml,
                settings=settings,
                legacy_checkpoint_timesteps=getattr(args, "legacy_checkpoint_timesteps", None),
                pe_gap_rule=getattr(args, "pe_gap_rule", None),
                reverse_mode=getattr(args, "reverse_mode", None),
                reverse_observed_input=getattr(args, "reverse_observed_input", None),
                acceleration=getattr(args, "acceleration", None),
                contrast_idx=getattr(args, "contrast_idx", None),
            )
        logger.info(f"Inference complete: {result}")
        return 0
    except Exception as e:
        logger.exception("Prediction failed")
        logger.error(f"Error during inference: {e}")
        return 1


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Predict command
    predict_parser = subparsers.add_parser(
        "predict",
        help="Run inference via the SSOT pipeline (resolved_config.json beside --model, or --config)",
    )
    predict_parser.add_argument(
        "--model", "-m", type=Path, required=True, help="Path to model checkpoint"
    )
    predict_parser.add_argument(
        "--input", "-i", type=Path, required=True, help="Input directory or file"
    )
    predict_parser.add_argument(
        "--output", "-o", type=Path, default=Path("output/"), help="Output directory"
    )
    # Optional so the config-less verb still PARSES (parser tests), but predict()
    # fails loud at run time without it (config = inference SSOT). See predict().
    predict_parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help="Training YAML that produced the checkpoint (SSOT for inference)",
    )
    predict_parser.add_argument(
        "--device",
        default=None,
        help="Device (cuda/cpu/auto). If unset, uses the config's device (training.device, then run.device).",
    )
    predict_parser.add_argument(
        "--from-yaml",
        action="store_true",
        help="Read the settings from --config even when resolved_config.json exists beside --model.",
    )
    add_legacy_timesteps_flag(predict_parser, "the checkpoint")
    add_pe_gap_rule_flag(predict_parser, "the checkpoint's model")
    add_reverse_override_flags(predict_parser, "the checkpoint")
    predict_parser.add_argument(
        "--acceleration",
        type=float,
        default=None,
        help=(
            "Cold diffusion: degrade each fully sampled input to the rung for this R over "
            "its acquired lines and sample from that rung, as validation does. An input "
            "carrying a 'mask' dataset keeps its mask; R then sets only the start timestep."
        ),
    )
    predict_parser.add_argument(
        "--contrast-idx",
        type=int,
        default=None,
        help=(
            "Contrast id for a kspace_cold_diffusion checkpoint trained with num_contrasts > 0. "
            "Default: the contrast keyword in each file name (M4Raw T1/T2/FLAIR/PD, or the "
            "arm's data.multi_contrast.contrast_map). A missing id raises."
        ),
    )
    predict_parser.set_defaults(func=predict)
