"""Utility for exporting PyTorch models to ONNX."""

from __future__ import annotations

import copy
import inspect
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from spectramr.shared.utils.onnx_dynamic_axes import build_dynamic_axes, extract_tensor_shape

logger = logging.getLogger(__name__)


def _with_mamba_fallback(model: torch.nn.Module) -> tuple[torch.nn.Module, int]:
    """Return ``(model, 0)`` or a deepcopy whose official-kernel MambaBlocks use the stock-op path.

    The mamba_ssm selective scan is a custom CUDA op ONNX cannot trace; the source module is
    never mutated. Host-side, once per export.
    """
    from spectramr.models.blocks.mamba_block import MambaBlock

    def official(m: torch.nn.Module) -> bool:
        return isinstance(m, MambaBlock) and getattr(m, "use_official", False)

    if not any(official(m) for m in model.modules()):
        return model, 0
    patched = copy.deepcopy(model)
    blocks = [m for m in patched.modules() if official(m)]
    for block in blocks:
        block.use_official = False
    logger.warning(
        "ONNX export: %d MambaBlock(s) switched to the Gated-Conv+GRU path, which is NOT "
        "equivalent to the trained selective-scan SSM.",
        len(blocks),
    )
    return patched, len(blocks)


def _reject_complex_inputs(sample: Any) -> None:
    """Raise if any tensor reachable in ``sample`` has a complex dtype.

    ONNX cannot represent complex tensors; exporting one silently produces a
    broken graph. MRI k-space must be converted to a real/interleaved-channel
    layout before export.
    """
    if isinstance(sample, torch.Tensor):
        if sample.is_complex():
            raise ValueError(
                "ONNX export received a complex-dtype input tensor "
                f"({sample.dtype}); ONNX has no complex type. Convert complex "
                "k-space to float32 [..., 2] by wrapping the model in "
                "spectramr.exports.complex_io.ComplexPackedModule and passing the packed tensor."
            )
        return
    if isinstance(sample, Mapping):
        for value in sample.values():
            _reject_complex_inputs(value)
        return
    if isinstance(sample, Sequence) and not isinstance(sample, (str, bytes)):
        for value in sample:
            _reject_complex_inputs(value)


def _assert_pinned_scopes_unquantized(path: Path, scopes: Sequence[str]) -> None:
    """Refuse an exported graph that quantizes a pinned (physics) scope; deletes it on refusal."""
    from spectramr.exports import _optional

    if not _optional.HAVE_ONNX:
        raise RuntimeError(
            "pinned_scopes were given but onnx is not installed; cannot verify them."
        )
    import onnx

    from spectramr.models.quantization.precision_policy import assert_no_qdq_on_pinned

    try:
        assert_no_qdq_on_pinned(onnx.load(path.as_posix()), scopes)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _varargs_dynamic_shapes(
    model: torch.nn.Module,
    export_args: tuple[Any, ...],
    input_names: Sequence[str],
    axes: Mapping[str, Mapping[int, str]],
    declared: Mapping[str, Mapping[int, str]],
) -> dict[str, Any]:
    """Dynamo export of a ``forward(*args)`` model cannot take ``dynamic_axes`` (torch matches the
    dict to the single varargs parameter and reports a tuple/dict mismatch); pass the equivalent
    ``dynamic_shapes``, one dict per positional argument, nested under the varargs parameter. Only
    axes the caller declared are made dynamic: inferred ones are skipped here because a symbolic
    size breaks the centred-FFT lowering (SymInt hashing, lifted fake constant)."""
    if not any(
        p.kind is inspect.Parameter.VAR_POSITIONAL
        for p in inspect.signature(model.forward).parameters.values()
    ):
        return {"dynamic_axes": dict(axes)}
    per_arg = tuple(
        {int(ax): torch.export.Dim.AUTO for ax in declared.get(name, {})}
        for name in input_names[: len(export_args)]
    )
    return {"dynamic_shapes": (per_arg,)}


class ONNXExporter:
    """Small convenience wrapper for :func:`torch.onnx.export`."""

    def __init__(
        self,
        opset_version: int = 17,
        dynamic_axes: Mapping[str, Mapping[int, str]] | None = None,
    ) -> None:
        self.opset_version = opset_version
        if dynamic_axes is None:
            self.dynamic_axes: dict[str, dict[int, str]] | None = None
        else:
            self.dynamic_axes = {name: dict(axes) for name, axes in dynamic_axes.items()}

    def export(
        self,
        model: torch.nn.Module,
        output_path: str | Path,
        input_sample: torch.Tensor | Sequence[Any] | None = None,
        output_sample: torch.Tensor | Sequence[Any] | None = None,
        pinned_scopes: Sequence[str] = (),
        **export_kwargs: Any,
    ) -> Path:
        """Export ``model`` to ONNX and return the written path."""

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if not isinstance(model, torch.nn.Module):
            msg = "model must be an instance of torch.nn.Module"
            raise TypeError(msg)

        model.eval()

        # No-silent-fallback (CLAUDE.md #9): a fabricated (1, 1) dummy would
        # trace the model at the wrong input shape and silently emit a broken
        # ONNX graph. Require a real sample to trace against.
        if input_sample is None:
            raise ValueError(
                "input_sample is required to trace the model for ONNX export; "
                "pass a representative input tensor (or tuple of tensors)."
            )
        sample_for_export: torch.Tensor | Sequence[Any] = input_sample

        if isinstance(sample_for_export, torch.Tensor):
            export_args: tuple[Any, ...] = (sample_for_export,)
        else:
            export_args = tuple(sample_for_export)

        # ONNX has no complex dtype: a complex input traces to a broken graph
        # (or a cryptic torch.onnx error). Fail loud with an actionable message
        # (CLAUDE.md #9). MRI models here operate on real/interleaved-channel
        # tensors, so convert complex k-space to a 2-channel real layout upstream.
        _reject_complex_inputs(export_args)

        input_shape = extract_tensor_shape(export_args)
        output_shape = extract_tensor_shape(output_sample)
        dynamic_axes = self.dynamic_axes or build_dynamic_axes(
            input_shape,
            output_shape,
        )

        input_names = list(export_kwargs.setdefault("input_names", ["input"]))
        output_names = list(export_kwargs.setdefault("output_names", ["output"]))

        for name in input_names:
            if name not in dynamic_axes:
                dynamic_axes[name] = dict(dynamic_axes.get("input", {0: "batch"}))

        for name in output_names:
            if name not in dynamic_axes:
                dynamic_axes[name] = dict(dynamic_axes.get("output", {0: "batch"}))

        export_model, n_patched = _with_mamba_fallback(model)
        try:
            torch.onnx.export(
                export_model,
                export_args,
                output_path.as_posix(),
                opset_version=self.opset_version,
                **(
                    _varargs_dynamic_shapes(
                        model, export_args, input_names, dynamic_axes, self.dynamic_axes or {}
                    )
                    if export_kwargs.get("dynamo")
                    else {"dynamic_axes": dynamic_axes}
                ),
                **export_kwargs,
            )  # type: ignore[misc]
        except Exception as exc:
            if output_path.exists():
                output_path.unlink()
            if n_patched and isinstance(exc, AttributeError):
                # The fallback layers are only built on the opt-in CPU/CI path.
                raise RuntimeError(
                    "a MambaBlock built with the official mamba_ssm kernel has no "
                    "Gated-Conv+GRU fallback layers or weights, so it cannot be exported to ONNX"
                ) from exc
            raise

        if pinned_scopes:
            _assert_pinned_scopes_unquantized(output_path, pinned_scopes)

        output_path.touch(exist_ok=True)
        return output_path
