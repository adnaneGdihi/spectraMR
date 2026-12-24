"""Fake-quant parametrization and hooks on core ops (SPEC-LIFECYCLE-001 Q2/Q3 primitives).

``torch.ao.quantization`` is deprecated here; both classes wrap ``torch.fake_quantize_*_affine``
(STE gradient, fp32, valid on Ada, V100 and P100). Cost class: about two elementwise ops per
quantized layer per step on device; scale builders are one vectorised reduction per layer.
"""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn.utils import parametrize

from spectramr.models.quantization.rules import physics_module_names
from spectramr.models.quantization.types import (
    LayerQuantRule,
    PhysicsModuleQuantError,
    QuantSpec,
    RangeTable,
)

_MIN_SCALE = 1e-8
_ORDER_ATTR = "_prequant_param_order"


def _bounds(bits: int) -> tuple[int, int]:
    if bits != 8:
        raise ValueError(f"only 8-bit fake-quant is supported, got bits={bits}")
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


class WeightFakeQuant(nn.Module):
    """``parametrize`` parametrization over ``torch.fake_quantize_per_channel_affine``."""

    def __init__(self, scale: torch.Tensor, axis: int, bits: int = 8) -> None:
        super().__init__()
        self.register_buffer("scale", scale)
        self.axis = axis
        self.bits = bits

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """Weight on the int grid, gradient passed through where the weight is in range.

        SPEC-LIFECYCLE-001 Q2.
        """
        qmin, qmax = _bounds(self.bits)
        zero = torch.zeros_like(self.scale, dtype=torch.int32)
        return torch.fake_quantize_per_channel_affine(
            weight, self.scale.float(), zero, self.axis, qmin, qmax
        )


class ActFakeQuant(nn.Module):
    """Per-tensor activation fake-quant over ``torch.fake_quantize_per_tensor_affine``."""

    def __init__(self, scale: torch.Tensor, bits: int = 8) -> None:
        super().__init__()
        self.register_buffer("scale", scale)
        self.bits = bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Straight-through: gradient equals mask x upstream, mask = x inside the clip range.

        SPEC-LIFECYCLE-001 Q3.
        """
        qmin, qmax = _bounds(self.bits)
        zero = torch.zeros((), dtype=torch.int32, device=x.device)
        return torch.fake_quantize_per_tensor_affine(
            x, self.scale.to(device=x.device, dtype=torch.float32), zero, qmin, qmax
        )


class _ActInputHook:
    """Forward pre-hook that fake-quantizes a layer's input; its type is how ``strip`` finds it."""

    def __init__(self, fq: ActFakeQuant) -> None:
        self.fq = fq

    def __call__(self, _module: nn.Module, args: tuple) -> tuple:
        return (self.fq(args[0]), *args[1:])


def weight_scales(weight: torch.Tensor, axis: int, bits: int = 8) -> torch.Tensor:
    """Symmetric per-channel scale ``amax / qmax`` along ``axis``, one reduction, no loop."""
    _, qmax = _bounds(bits)
    others = [d for d in range(weight.dim()) if d != axis]
    return (weight.detach().abs().amax(dim=others) / qmax).clamp_min(_MIN_SCALE)


def ops_entry_from(
    model: nn.Module,
    layers: Mapping[str, LayerQuantRule],
    table: RangeTable | None = None,
    *,
    per_tensor: bool = False,
) -> dict[str, dict[str, torch.Tensor]]:
    """``{"weight_scales", "act_scales"}`` for ``layers``: weights from ``model``, acts from ``table``.

    ``per_tensor`` repeats one scale over the channels, so the weight-only method keeps one scale.
    """
    w = {}
    for n, r in layers.items():
        weight = model.get_submodule(n).weight
        scale = weight_scales(weight, r.weight_axis)
        if per_tensor:
            scale = scale.amax().expand_as(scale).clone()
        w[n] = scale
    a = {}
    if table is not None:
        a = {n: torch.tensor(table.rows[n].scale) for n in layers if n in table.rows}
    return {"weight_scales": w, "act_scales": a}


def strip(model: nn.Module) -> nn.Module:
    """Remove every parametrization and hook so ``state_dict`` keys match the plain model again.

    SPEC-LIFECYCLE-001 Q2. Host-side, once.
    """
    for module in model.modules():
        if parametrize.is_parametrized(module):
            for name in list(module.parametrizations):
                parametrize.remove_parametrizations(module, name, leave_parametrized=False)
            order = module.__dict__.pop(_ORDER_ATTR, None)
            if order is not None:  # remove re-appends the weight: restore its original position
                module._parameters = {k: module._parameters[k] for k in order}
        for key in [k for k, h in module._forward_pre_hooks.items() if isinstance(h, _ActInputHook)]:
            del module._forward_pre_hooks[key]
    return model


def apply_quant_spec(
    model: nn.Module, spec: QuantSpec, ops_entry: Mapping[str, Mapping[str, torch.Tensor]]
) -> nn.Module:
    """Attach fake-quant per ``spec`` with the scales in ``ops_entry``; a physics module raises.

    SPEC-LIFECYCLE-001 Q4. The one infer-load owner; host-side, once per load.
    """
    physics = physics_module_names(model)
    bad = sorted(set(spec.layers) & physics)
    if bad:
        raise PhysicsModuleQuantError(f"quantization targets physics modules: {bad}")
    w_scales, a_scales = ops_entry["weight_scales"], ops_entry["act_scales"]
    for name, rule in spec.layers.items():
        module = model.get_submodule(name)
        if name not in w_scales:
            raise KeyError(f"no weight scale for quantized layer {name!r}")
        fq = WeightFakeQuant(w_scales[name].detach().clone(), rule.weight_axis, spec.weight_bits)
        module.__dict__[_ORDER_ATTR] = list(module._parameters)
        parametrize.register_parametrization(module, "weight", fq)
        if spec.method == "int8_static":
            if name not in a_scales:
                raise KeyError(f"int8_static needs an activation scale for layer {name!r}")
            module.register_forward_pre_hook(_ActInputHook(ActFakeQuant(a_scales[name].clone())))
    return model
