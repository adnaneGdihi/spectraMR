"""The physics precision pin (SPEC-LIFECYCLE-001 Q4).

``is_physics_module`` (``models/physics_modules.py``) is the only predicate; nothing here takes one.
Cost class: ``pinned_modules`` and the assertions host-side once per export; ``PinnedPrecision``
one input cast per call on device; not measured.
"""

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from spectramr.models.physics_modules import is_physics_module
from spectramr.models.quantization.types import (
    PinnedDtypeName,
    PinnedPrecisionError,
    PinnedScopeQuantError,
)

DTYPES: dict[str, torch.dtype] = {"fp32": torch.float32, "fp16": torch.float16}
_COMPLEX_OF = {torch.float32: torch.complex64, torch.float16: torch.complex32}
_QDQ = ("QuantizeLinear", "DequantizeLinear")


def pinned_modules(model: nn.Module) -> dict[str, nn.Module]:
    """Dotted name -> module for every module ``is_physics_module`` accepts.

    SPEC-LIFECYCLE-001 Q4. Host-side, one module walk.
    """
    return {name: m for name, m in model.named_modules() if is_physics_module(m)}


class PinnedPrecision(nn.Module):
    """Run ``inner`` with autocast off and inputs cast to the pinned dtype (FFT stays complex64)."""

    def __init__(self, inner: nn.Module, dtype: PinnedDtypeName = "fp32") -> None:
        super().__init__()
        if dtype not in DTYPES:
            raise ValueError(f"pinned dtype must be one of {sorted(DTYPES)}, got {dtype!r}")
        self.inner = inner
        self.dtype = dtype

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "inner":
                raise
            return getattr(self.inner, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """SPEC-LIFECYCLE-001 Q4. fp32: autocast off; fp16: autocast forced to fp16."""
        target = DTYPES[self.dtype]

        def cast(x: Any) -> Any:
            return x.to(target) if isinstance(x, torch.Tensor) and x.is_floating_point() else x

        first = next((a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)), None)
        device_type = first.device.type if first is not None else "cpu"
        with torch.autocast(device_type, dtype=target, enabled=self.dtype == "fp16"):
            return self.inner(*(cast(a) for a in args), **{k: cast(v) for k, v in kwargs.items()})


def pin_physics_modules(
    model: nn.Module, dtype: PinnedDtypeName = "fp32"
) -> tuple[nn.Module, tuple[str, ...]]:
    """Wrap every outermost physics module in ``PinnedPrecision``; return ``(model, scopes)``.

    Idempotent: an already-wrapped module is left alone. SPEC-LIFECYCLE-001 Q4. Host-side, once.
    """
    scopes: list[str] = []
    for name, module in model.named_modules():
        if any(name.startswith(f"{s}.") or (s == "" and name) for s in scopes):
            continue  # nested inside an already-chosen scope
        if isinstance(module, PinnedPrecision) or is_physics_module(module):
            scopes.append(name)
    for name in scopes:
        module = model.get_submodule(name)
        if isinstance(module, PinnedPrecision):
            continue
        wrapped = PinnedPrecision(module, dtype)
        if not name:
            return wrapped, ("",)
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, wrapped)
    return model, tuple(scopes)


def assert_pinned_dtypes(model: nn.Module, dtype: PinnedDtypeName, *example: Any) -> None:
    """Run ``model(*example)`` and raise ``PinnedPrecisionError`` if any pinned module's output
    dtype differs from ``dtype`` (a direct dtype compare: ``PrecisionAwareCaster`` lives in
    ``infrastructure/``, which ``models/`` must not import).

    SPEC-LIFECYCLE-001 Q4. One forward pass, hooks on pinned modules only.
    """
    real = DTYPES[dtype]
    errors: list[str] = []
    handles = []

    def make_hook(name: str):
        def hook(_m: nn.Module, _inp: Any, out: Any) -> None:
            for t in out if isinstance(out, tuple | list) else (out,):
                if not isinstance(t, torch.Tensor) or not (t.is_floating_point() or t.is_complex()):
                    continue
                expected = _COMPLEX_OF[real] if t.is_complex() else real
                if t.dtype != expected:
                    errors.append(f"{name}: expected {expected}, got {t.dtype}")

        return hook

    for name, module in pinned_modules(model).items():
        handles.append(module.register_forward_hook(make_hook(name)))
    try:
        with torch.no_grad():
            model(*example)
    finally:
        for h in handles:
            h.remove()
    if errors:
        raise PinnedPrecisionError("; ".join(errors))


def _under(name: str, scopes: Sequence[str]) -> bool:
    parts = name.replace(".", "/").strip("/")
    return any(
        parts == s or parts.startswith(f"{s}/") for s in (x.replace(".", "/") for x in scopes)
    )


def _node_scopes(node: Any) -> list[str]:
    """Names a graph node answers to: its own and the dynamo ``namespace`` metadata entry."""
    names = [node.name]
    for prop in node.metadata_props:
        if prop.key == "namespace":
            names.extend(seg.split(":")[0].strip() for seg in prop.value.split("/"))
            names.append("/".join(seg.split(":")[0].strip() for seg in prop.value.split("/")))
    return names


def assert_no_qdq_on_pinned(onnx_model: Any, scopes: Sequence[str]) -> None:
    """Raise ``PinnedScopeQuantError`` when a QuantizeLinear/DequantizeLinear node feeds a node
    whose name sits under one of ``scopes``. ``onnx_model`` is an ``onnx.ModelProto``.

    SPEC-LIFECYCLE-001 Q4. One walk over graph nodes, host-side; not measured.
    """
    graph = onnx_model.graph
    producer = {out: n for n in graph.node for out in n.output}
    if any(n.op_type in _QDQ for n in graph.node) and not any(
        "/" in n.name or n.metadata_props for n in graph.node
    ):
        # dynamo exports name nodes node_<op>_<i>: with QDQ present, nothing can be attributed
        raise PinnedScopeQuantError("graph has QDQ nodes but no scoped node names; cannot verify")
    bad: list[str] = []
    for node in graph.node:
        if not any(_under(nm, scopes) for nm in _node_scopes(node)):
            continue
        if node.op_type in _QDQ:
            bad.append(f"{node.name} ({node.op_type}) inside a pinned scope")
        for inp in node.input:
            src = producer.get(inp)
            if src is not None and src.op_type in _QDQ:
                bad.append(f"{src.name} ({src.op_type}) feeds {node.name}")
    if bad:
        raise PinnedScopeQuantError("; ".join(bad))
