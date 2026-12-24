"""Quant-rule registry and resolution (SPEC-LIFECYCLE-001 Q2).

Cost class: host-side, once per run, one pass over ``named_modules``.
"""

from collections.abc import Callable

from torch import nn

from spectramr.models.physics_modules import is_physics_module
from spectramr.models.quantization.types import LayerQuantRule, RuleResolution

#: module type -> rule factory; filled by ``register_quant_rule``.
QUANT_RULES: dict[type[nn.Module], Callable[[], LayerQuantRule]] = {}

_NOT_QUANTIZED = {
    nn.modules.batchnorm._NormBase: "normalization layer: statistics stay fp32",
    nn.modules.normalization.LayerNorm: "normalization layer: statistics stay fp32",
    nn.modules.normalization.GroupNorm: "normalization layer: statistics stay fp32",
    nn.modules.instancenorm._InstanceNorm: "normalization layer: statistics stay fp32",
    nn.Softmax: "softmax: range is data-dependent and exp amplifies rounding",
    nn.LogSoftmax: "softmax: range is data-dependent and exp amplifies rounding",
}


def register_quant_rule(
    module_type: type[nn.Module],
) -> Callable[[Callable[[], LayerQuantRule]], Callable[[], LayerQuantRule]]:
    """Decorator mapping ``module_type`` to a ``LayerQuantRule`` factory; a duplicate type raises.

    SPEC-LIFECYCLE-001 Q2. Conv and Linear: axis 0; ConvTranspose: axis 1; activations per tensor.
    """

    def deco(factory: Callable[[], LayerQuantRule]) -> Callable[[], LayerQuantRule]:
        if module_type in QUANT_RULES:
            raise ValueError(f"quant rule for {module_type.__name__} is already registered")
        QUANT_RULES[module_type] = factory
        return factory

    return deco


def _register_builtin(types: tuple[type[nn.Module], ...], axis: int) -> None:
    for module_type in types:
        register_quant_rule(module_type)(lambda axis=axis: LayerQuantRule(weight_axis=axis))


_register_builtin((nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear), axis=0)
# ConvTranspose stores (in, out, ...): the output channel is dim 1, not dim 0.
_register_builtin((nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d), axis=1)


def physics_module_names(model: nn.Module) -> set[str]:
    """Dotted names of every module that is, or sits under, a module ``is_physics_module`` accepts."""
    names: set[str] = set()
    for prefix, module in model.named_modules():
        if is_physics_module(module):
            names.update(n for n, _ in module.named_modules(prefix=prefix))
    return names


def _rule_for(module: nn.Module) -> LayerQuantRule | None:
    for cls in type(module).__mro__:
        if cls in QUANT_RULES:
            return QUANT_RULES[cls]()
    return None


def _reason(module: nn.Module) -> str:
    for cls, why in _NOT_QUANTIZED.items():
        if isinstance(module, cls):
            return why
    return f"no quant rule registered for {type(module).__name__}"


def resolve_rules(model: nn.Module) -> RuleResolution:
    """Rule per quantizable module; norms, softmax, adds, unregistered types and every module
    ``is_physics_module`` accepts are listed in ``unquantized`` with a reason.

    SPEC-LIFECYCLE-001 Q2/Q4. Host-side, once per run.
    """
    physics = physics_module_names(model)
    out = RuleResolution()
    for name, module in model.named_modules():
        if not name or next(module.children(), None) is not None:
            continue  # the root and containers are not quantized themselves
        if name in physics:
            out.unquantized[name] = "physics module: stays unquantized"
        elif (rule := _rule_for(module)) is not None:
            out.rules[name] = rule
        else:
            out.unquantized[name] = _reason(module)
    return out
