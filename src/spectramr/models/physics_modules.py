"""Which ``nn.Module`` classes are physics (SPEC-LIFECYCLE-001 X5).

A physics module (data consistency, forward operator, coil combination) must reach every
lifecycle stage unchanged, so one predicate owns the set. Each class opts in explicitly by
declaring ``IS_PHYSICS_MODULE: ClassVar[bool] = True`` in its own body; a class never becomes
physics by name pattern, and the set is never inferred from ``requires_grad``.
"""

from __future__ import annotations

from torch import nn

__all__ = ["PHYSICS_MARKER", "is_physics_module", "physics_parameter_names"]

#: Class attribute that marks a physics module; see the module docstring.
PHYSICS_MARKER = "IS_PHYSICS_MODULE"


def is_physics_module(module: nn.Module) -> bool:
    """Whether ``module`` is an instance of a class that declares ``PHYSICS_MARKER = True``."""
    return getattr(type(module), PHYSICS_MARKER, False) is True


def physics_parameter_names(model: nn.Module) -> tuple[str, ...]:
    """Dotted names of every parameter and buffer owned by a physics module inside ``model``.

    Frozen or not: an unfrozen physics layer must stay in the set. Names are the persistent
    ``state_dict`` keys, so each one is present in a gathered checkpoint. Host-side, once per
    capture (cheap: one module walk).
    """
    state = set(model.state_dict(keep_vars=True))
    names: set[str] = set()
    for prefix, module in model.named_modules():
        if is_physics_module(module):
            head = f"{prefix}." if prefix else ""
            names.update(n for n in state if n.startswith(head))
    return tuple(sorted(names))
