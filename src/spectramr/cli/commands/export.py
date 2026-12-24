"""``spectramr export``."""

import argparse
import logging
from pathlib import Path

from spectramr.cli.commands._shared import _apply_log_level
from spectramr.cli.inference_dispatch import add_legacy_timesteps_flag, add_pe_gap_rule_flag

logger = logging.getLogger(__name__)


def export_output_paths(model: Path, fmt: str) -> tuple[Path | None, Path | None]:
    """Return ``(onnx_path, torchscript_path)`` beside ``model``; ``None`` when not requested."""
    onnx_path = model.parent / f"{model.stem}.onnx" if fmt in ("onnx", "both") else None
    ts_path = (
        model.parent / f"{model.stem}.torchscript.pt" if fmt in ("torchscript", "both") else None
    )
    for out in (onnx_path, ts_path):
        if out is not None and out.resolve() == model.resolve():
            raise ValueError(f"export would overwrite the input checkpoint {model}")
    return onnx_path, ts_path


def int8_output_path(model: Path, fmt: str) -> Path | None:
    """Return ``<stem>.int8_dynamic.pt`` beside ``model`` when requested, else ``None``."""
    return model.parent / f"{model.stem}.int8_dynamic.pt" if fmt == "int8_dynamic" else None


def export(args: argparse.Namespace) -> int:
    """Export model to ONNX, TorchScript or dynamic INT8."""
    import torch

    logger.info(f"Exporting model: {args.model}")
    logger.info(f"Format: {args.format}")

    model_path = Path(args.model)  # the argparse type, but `export` is also public API
    try:
        # refuse before any work if it would clobber the input
        export_output_paths(model_path, args.format)
        from spectramr.infrastructure.checkpointing.restore import weights
        from spectramr.infrastructure.training.builders.model_builder import ModelBuilder
        from spectramr.infrastructure.validation.inference_settings import (
            resolve_inference_settings,
        )
        from spectramr.models.quantization.precision_policy import pin_physics_modules
        from spectramr.shared.utils.data_utils import get_sample_batch

        config, _source = resolve_inference_settings(
            args.config,
            args.model,
            legacy_checkpoint_timesteps=getattr(args, "legacy_checkpoint_timesteps", None),
            pe_gap_rule=getattr(args, "pe_gap_rule", None),
        )
        _apply_log_level(config)
        model = (
            ModelBuilder(config, torch.device("cpu"))
            .build_generator()
            .validate()
            .build()["generator"]
        )
        # exact: an export is a frozen artifact for another runtime, so a partial load
        # would ship random weights inside an authoritative-looking file.
        weights(args.model, "generator", model, policy="exact")

        model.eval()
        # Physics layers (DC, FFT, coil combination) keep fp32 whatever autocast an export tool applies.
        model, pinned_scopes = pin_physics_modules(model, "fp32")

        # Resolve a sample input for tracing
        try:
            sample_input = get_sample_batch(config, device=torch.device("cpu"))
        except Exception as e:
            logger.error(f"Failed to load real data sample from dataloader: {e}")
            logger.error("Fail-fast strict architecture prohibits synthetic fallbacks.")
            return 1

        onnx_path, ts_path = export_output_paths(model_path, args.format)
        int8_path = int8_output_path(model_path, args.format)

        if onnx_path is not None:
            logger.info(f"Exporting ONNX to: {onnx_path}")
            # Single ONNX export SSOT: ONNXExporter enforces the no-dummy guard
            # (we pass the REAL ``sample_input``), infers per-rank dynamic axes,
            # rejects complex inputs (ONNX has no complex dtype), and cleans up a
            # partial file on failure — replacing the inline torch.onnx.export.
            from spectramr.exports.onnx import ONNXExporter

            ONNXExporter(opset_version=17).export(
                model,
                onnx_path,
                input_sample=sample_input,
                input_names=["input"],
                output_names=["output"],
                pinned_scopes=pinned_scopes,
            )
            logger.info(f"  ONNX export successful: {onnx_path}")

        if ts_path is not None:
            logger.info(f"Exporting TorchScript to: {ts_path}")
            scripted = torch.jit.trace(model, sample_input)
            scripted.save(ts_path)
            logger.info(f"  TorchScript export successful: {ts_path}")

        if int8_path is not None:
            from spectramr.exports.int8_dynamic import export_int8_dynamic

            logger.info(f"Exporting dynamic INT8 to: {int8_path}")
            export_int8_dynamic(model, int8_path)
            logger.info(f"  INT8 export successful: {int8_path}")

        return 0

    except Exception as e:
        logger.error(f"Error during export: {e}")
        return 1


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    export_parser = subparsers.add_parser("export", help="Export model")
    export_parser.add_argument(
        "--model", "-m", type=Path, required=True, help="Path to model checkpoint"
    )
    export_parser.add_argument(
        "--config",
        "-c",
        type=Path,
        required=True,
        help="Path to training config YAML (required for real data fetching)",
    )
    export_parser.add_argument(
        "--format",
        "-f",
        choices=["onnx", "torchscript", "both", "int8_dynamic"],
        default="onnx",
        help="Export format; written beside the checkpoint as <stem>.onnx, <stem>.torchscript.pt "
        "or <stem>.int8_dynamic.pt (CPU qint8 weights of Linear/GRU/Conv1d)",
    )
    add_legacy_timesteps_flag(export_parser, "the checkpoint")
    add_pe_gap_rule_flag(export_parser, "the checkpoint's model")
    export_parser.set_defaults(func=export)
