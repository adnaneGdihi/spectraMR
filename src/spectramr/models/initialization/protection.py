"""Declared protection from ``model.initialization``: a module states what it set on purpose.

Three declarations, each made where the deliberate state is created, so the initialiser
never holds a name list:

* :func:`mark_init_protected` on one module instance (a zero gate, a pretrained subtree);
* :func:`init_protected_type` on a layer class whose every instance owns its own
  initialisation (a KAN layer); subclasses inherit it;
* :func:`builds_layers_lazily` on a model class that creates layers after construction,
  which a non-default scheme would never reach, so the initialiser refuses it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from torch import nn

__all__ = [
    "builds_layers_lazily",
    "init_protected_type",
    "init_protection",
    "kan_layer",
    "lazy_layer_reason",
    "mark_init_protected",
    "protected_type_reason",
]

#: Instance attribute; in ``__dict__`` so it survives ``deepcopy`` and stays out of the state dict.
_MARKER = "_spectramr_init_protected"

_PROTECTED_TYPES: dict[type[nn.Module], str] = {}
_LAZY_TYPES: dict[type[nn.Module], str] = {}

M = TypeVar("M", bound=type[nn.Module])


def _reason(reason: str, what: str) -> str:
    if not reason or not reason.strip():
        raise ValueError(f"{what} needs a non-empty reason")
    return reason


def mark_init_protected(
    module: nn.Module, reason: str, *, params: tuple[str, ...] | None = None
) -> nn.Module:
    """Protect ``module`` from re-initialisation and return it.

    Args:
        module: The module whose initialisation is deliberate.
        reason: Why, in a few words; stamped into provenance.
        params: ``None`` protects the whole subtree. A tuple protects only these direct
            parameters of ``module``; each must exist.

    Raises:
        ValueError: An empty reason, an empty tuple, or a name that is not a parameter.
    """
    _reason(reason, "mark_init_protected")
    if params is not None:
        params = tuple(params)
        if not params:
            raise ValueError("mark_init_protected: params=() protects nothing; pass None or names")
        missing = [p for p in params if module._parameters.get(p) is None]
        if missing:
            raise ValueError(
                f"mark_init_protected: {type(module).__name__} has no parameter(s) {missing}; "
                f"has {sorted(k for k, v in module._parameters.items() if v is not None)}"
            )
    module.__dict__[_MARKER] = (reason, params)
    return module


def init_protection(module: nn.Module) -> tuple[str, tuple[str, ...] | None] | None:
    """The ``(reason, params)`` declared on ``module`` itself, or ``None``."""
    return module.__dict__.get(_MARKER)


def _class_decorator(registry: dict[type[nn.Module], str], reason: str) -> Callable[[M], M]:
    def decorator(cls: M) -> M:
        if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
            raise TypeError(f"{cls!r} is not an nn.Module subclass")
        registry[cls] = reason
        return cls

    return decorator


def _by_mro(registry: dict[type[nn.Module], str], module: nn.Module) -> str | None:
    for klass in type(module).__mro__:
        if klass in registry:
            return registry[klass]
    return None


def init_protected_type(reason: str) -> Callable[[M], M]:
    """Class decorator: every instance of the class (or a subclass) is protected whole."""
    return _class_decorator(_PROTECTED_TYPES, _reason(reason, "init_protected_type"))


def protected_type_reason(module: nn.Module) -> str | None:
    """The reason declared on ``type(module)`` or a base class, or ``None``."""
    return _by_mro(_PROTECTED_TYPES, module)


#: The one declaration every KAN layer class carries: spline, basis and base path together.
kan_layer = init_protected_type("KAN layer owns its spline and base initialisation")


def builds_layers_lazily(reason: str) -> Callable[[M], M]:
    """Class decorator: the model creates layers after construction (``reason`` says where)."""
    return _class_decorator(_LAZY_TYPES, _reason(reason, "builds_layers_lazily"))


def lazy_layer_reason(module: nn.Module) -> str | None:
    """The lazy-construction declaration on ``type(module)`` or a base class, or ``None``."""
    return _by_mro(_LAZY_TYPES, module)
