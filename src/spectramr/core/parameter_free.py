"""Whether a model is a declared parameter-free solver, and what such a run may do.

A classical reconstruction (FISTA on a fixed objective) sits where a network sits so
that a strategy grades it on the same validation path, but it has nothing to
optimise and nothing to load. That is a property the model DECLARES with the class
attribute ``parameter_free = True``; it is never inferred from a parameter count,
because a network whose layers failed to register would then be graded as a
"baseline" with no checkpoint (non-negotiable 3). The two disagreements both raise.

One owner (non-negotiable 17): the optimizer builder, the validate-only path and the
run guard all ask :func:`declares_parameter_free`.
"""

from __future__ import annotations

from typing import Any

from spectramr.core.module_utils import unwrap_model

__all__ = [
    "class_is_parameter_free",
    "declares_parameter_free",
    "require_no_optimizer_model",
    "require_parameter_free_run",
    "strategy_builds_no_optimizer",
]


def _numel(p: Any) -> int:
    """The parameter's full size: ZeRO-3 empties the tensor and keeps the size in ``ds_numel``."""
    return int(getattr(p, "ds_numel", p.numel()))


def class_is_parameter_free(model_cls: Any) -> bool:
    """``True`` iff the model class declares ``parameter_free = True``; asked before a model exists."""
    return getattr(model_cls, "parameter_free", False) is True


def strategy_builds_no_optimizer(strategy_cls: Any) -> bool:
    """``True`` iff the strategy class declares ``builds_no_optimizer = True``.

    Such a strategy loads a fit (its model holds only frozen parameters) and trains nothing,
    so the optimizer builder skips it and the run guard grades it like a parameter-free model.
    """
    return getattr(strategy_cls, "builds_no_optimizer", False) is True


def require_no_optimizer_model(model: Any) -> None:
    """Raise when a no-optimizer strategy is handed a model with trainable parameters."""
    module = unwrap_model(model)
    trainable = sum(_numel(p) for p in module.parameters() if p.requires_grad)
    if trainable:
        raise ValueError(
            f"{type(module).__name__} is driven by a strategy that builds no optimizer, but "
            f"holds {trainable} trainable parameters; they would never be stepped."
        )


def declares_parameter_free(model: Any) -> bool:
    """``True`` iff ``model`` declares ``parameter_free`` and indeed holds no parameters.

    A wrapper declares it through ``parameter_free_via``, the attribute naming its inner
    solver (``None`` when the arm built a network there).

    Raises:
        ValueError: a declared model that holds parameters, or an undeclared one
            that holds none.
    """
    import torch.nn as nn

    module = unwrap_model(model)
    if not isinstance(module, nn.Module):
        return False
    # Read from the class, and only a literal True: a mock answers any attribute.
    declared = class_is_parameter_free(type(module))
    # A wrapper names the attribute holding its solver; it is parameter-free when that is.
    via = getattr(type(module), "parameter_free_via", None)
    if not declared and isinstance(via, str):
        inner = getattr(module, via, None)
        declared = inner is not None and class_is_parameter_free(type(inner))
    count = sum(_numel(p) for p in module.parameters())
    name = type(module).__name__
    if declared and count:
        raise ValueError(
            f"{name} declares parameter_free but holds {count} parameters; a solver "
            "with weights must be trained or loaded like any network."
        )
    if not declared and count == 0:
        raise ValueError(
            f"{name} holds no parameters and does not declare parameter_free. If it is "
            "a classical solver, set `parameter_free = True` on the class; if it is a "
            "network, its layers did not register."
        )
    return declared


def require_parameter_free_run(
    model: Any, *, validate_only: bool, resume: Any, builds_no_optimizer: bool = False
) -> bool:
    """Check what a run may do with ``model``; returns whether the run is parameter-free.

    The run is parameter-free when the model declares it, or when its strategy builds no
    optimizer (the model then holds only the frozen fit, so it is checked for trainables and
    not for declaration). Such a run is graded by ``--validate-only`` with no checkpoint.
    Training it, or resuming it, has no meaning and raises.
    """
    if model is None:
        return False
    if builds_no_optimizer:
        require_no_optimizer_model(model)
    elif not declares_parameter_free(model):
        return False
    name = type(unwrap_model(model)).__name__
    if not validate_only:
        raise ValueError(
            f"{name} is parameter-free: there is nothing to train. Grade it with "
            "`spectramr train --config <arm>.yaml --validate-only`."
        )
    if resume:
        raise ValueError(
            f"{name} is parameter-free and has no checkpoint to resume; drop --resume."
        )
    return True
