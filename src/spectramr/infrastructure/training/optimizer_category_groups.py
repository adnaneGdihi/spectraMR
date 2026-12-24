"""The ratios of the model-defined optimizer categories.

``optimization.optimizer.category_groups`` declares the learning-rate and weight-decay
multipliers of the parameter categories a model's ``get_differential_lr_param_groups``
groups apart. The model keeps membership (which parameters are KAN spline coefficients or
attention residual scalars); the optimizer owns the ratios. The former ``model_kwargs``
spellings are refused (``model_kwarg_relocations``).

:func:`resolve_category_ratios` returns the keyword arguments the model's method takes,
named as its parameters: ``kan_lr_ratio``, ``kan_weight_decay_ratio`` and
``attention_gamma_lr_ratio``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

__all__ = [
    "CATEGORY_KWARGS",
    "LEGACY_RATIO_KEYS",
    "require_category_parameters",
    "resolve_category_ratios",
]

#: Each category's multipliers, and the parameter of ``get_differential_lr_param_groups``
#: each one reaches. The parameter names are the legacy ``model_kwargs`` spellings.
CATEGORY_KWARGS: dict[str, dict[str, str]] = {
    "kan_spline": {
        "lr_multiplier": "kan_lr_ratio",
        "weight_decay_multiplier": "kan_weight_decay_ratio",
    },
    "attention_gamma": {"lr_multiplier": "attention_gamma_lr_ratio"},
}

#: Each ``get_differential_lr_param_groups`` ratio parameter, with its category.
LEGACY_RATIO_KEYS: dict[str, str] = {
    kwarg: category for category, fields in CATEGORY_KWARGS.items() for kwarg in fields.values()
}


def resolve_category_ratios(optimizer: Any) -> dict[str, float]:
    """The declared categories' ratios, as ``get_differential_lr_param_groups`` kwargs.

    Args:
        optimizer: The ``optimization.optimizer`` block (``None`` reads no field).

    Returns:
        ``{parameter: ratio}`` for every parameter of every declared category; an
        undeclared multiplier of a declared category takes 1.0. Empty when nothing
        is declared, so the model's own defaults apply.
    """
    declared = dict(getattr(optimizer, "category_groups", None) or {})
    out: dict[str, float] = {}
    for category, group in declared.items():
        for field, kwarg in CATEGORY_KWARGS[category].items():
            out[kwarg] = float(getattr(group, field))
    return out


def require_category_parameters(method: Any, ratios: Mapping[str, float]) -> None:
    """Raise unless ``method`` names every parameter in ``ratios``.

    ``method`` is the model's ``get_differential_lr_param_groups``, or ``None`` when the
    model has none; either way a declared category that cannot reach it raises.
    """
    if not ratios:
        return
    params = set() if method is None else set(inspect.signature(method).parameters)
    missing = sorted(set(ratios) - params)
    if missing:
        categories = sorted({LEGACY_RATIO_KEYS[k] for k in missing})
        raise ValueError(
            f"optimization.optimizer.category_groups declares {categories}, but the model's "
            f"get_differential_lr_param_groups takes no {missing}: the model defines no such "
            "parameter category."
        )
