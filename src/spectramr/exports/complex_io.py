"""Complex-tensor export contract: real/imag packing at the ONNX boundary (SPEC-LIFECYCLE-001 Q5).

ONNX has no complex dtype. A complex tensor crosses the boundary as float32 with a trailing
dimension of size 2 (real, imag), which is also the layout of the ONNX ``DFT`` operator.
Not imported by ``spectramr.exports``; nothing registers or mounts it yet.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

#: The one complex dtype that has a wire layout; any other complex spec raises (no silent default).
PACKED_DTYPE = "complex64"


def _is_packed(spec: "TensorSpec") -> bool:
    """Whether ``spec`` crosses the boundary as ``[..., 2]`` float32; raises on any other complex."""
    dtype = getattr(torch, spec.dtype, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"tensor {spec.name!r}: unknown dtype {spec.dtype!r}")
    if dtype.is_complex and spec.dtype != PACKED_DTYPE:
        raise ValueError(f"tensor {spec.name!r}: only {PACKED_DTYPE} is packable, got {spec.dtype}")
    return dtype.is_complex


def _as_complex(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.shape[-1] != 2 or x.is_complex():
        raise ValueError(
            f"tensor {name!r}: packed complex must be real with last dim 2, got {tuple(x.shape)}"
        )
    return torch.view_as_complex(x.contiguous())


@dataclass(frozen=True)
class TensorSpec:
    """One graph input or output: ``dtype`` is the model-side dtype (e.g. ``"complex64"``)."""

    name: str
    dtype: str
    shape: tuple[int | str, ...]


@dataclass(frozen=True)
class ExportIOContract:
    """Model-side I/O of an exported graph; complex specs are packed on the wire."""

    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]


def _freeze_complex_buffers(model: nn.Module) -> None:
    """Re-register complex buffers as frozen parameters (same names, same values).

    torch.export leaks a fake constant when an FFT output is multiplied by a complex *buffer*
    (observed on torch 2.13); the same tensor as a parameter exports.
    """
    for module in model.modules():
        for name, buf in list(module._buffers.items()):
            if buf is not None and buf.is_complex():
                del module._buffers[name]
                module.register_parameter(name, nn.Parameter(buf, requires_grad=False))


class ComplexPackedModule(nn.Module):
    """Wrap ``model`` so complex I/O crosses the graph boundary as float32 ``[..., 2]``.

    ``forward(*packed)`` applies ``view_as_complex`` to inputs whose spec dtype is complex64,
    calls the model, and returns ``view_as_real`` of complex outputs.

    Complex buffers of ``model`` become frozen parameters (see ``_freeze_complex_buffers``).

    SPEC-LIFECYCLE-001 Q5. Cost class: per call on device, two views, no copy (a copy only when
    an input is non-contiguous); not measured.
    """

    def __init__(self, model: nn.Module, contract: ExportIOContract) -> None:
        super().__init__()
        _freeze_complex_buffers(model)
        self.model = model
        self.contract = contract

    def forward(self, *packed: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        specs = self.contract.inputs
        if len(packed) != len(specs):
            raise ValueError(f"contract declares {len(specs)} inputs, got {len(packed)}")
        args = [
            _as_complex(x, s.name) if _is_packed(s) else x
            for x, s in zip(packed, specs, strict=True)
        ]
        out = self.model(*args)
        outs = (out,) if isinstance(out, torch.Tensor) else tuple(out)
        specs_out = self.contract.outputs
        if len(outs) != len(specs_out):
            raise ValueError(
                f"contract declares {len(specs_out)} outputs, model returned {len(outs)}"
            )
        packed_out = tuple(
            torch.view_as_real(o) if _is_packed(s) else o
            for o, s in zip(outs, specs_out, strict=True)
        )
        return packed_out[0] if len(packed_out) == 1 else packed_out


def unpack(
    outputs: torch.Tensor | Sequence[torch.Tensor], contract: ExportIOContract
) -> tuple[torch.Tensor, ...]:
    """Runtime inverse of the output packing: ``view_as_complex`` where the spec is complex64.

    SPEC-LIFECYCLE-001 Q5. Cost class: per call, views only; not measured.
    """
    outs = (outputs,) if isinstance(outputs, torch.Tensor) else tuple(outputs)
    if len(outs) != len(contract.outputs):
        raise ValueError(f"contract declares {len(contract.outputs)} outputs, got {len(outs)}")
    return tuple(
        _as_complex(o, s.name) if _is_packed(s) else o
        for o, s in zip(outs, contract.outputs, strict=True)
    )
