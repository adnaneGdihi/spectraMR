"""What a strategy class declares and which ``train_step`` or hook it runs; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.enums import HeldOutLevelKind
from spectramr.infrastructure.solver_seats.build import declares_seats
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin


def applies_declared_target_chain(self) -> bool:
    """Whether the ``train_step`` this instance runs applies a declared ``pre_loss_target``.

    The flag belongs to the class that defines the ``train_step`` in use, so a subclass
    that overrides ``train_step`` cannot inherit a parent's claim.
    """
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    owner = next(k for k in type(self).__mro__ if "train_step" in k.__dict__)
    return owner is BaseTrainingStrategy or bool(owner.__dict__.get("applies_pre_loss_target"))


def applies_declared_input_chain(self) -> bool:
    """Whether the ``train_step`` this instance runs applies a declared ``pre_model``.

    ``base.train_step`` applies it; an override that neither delegates to it nor
    applies the chain itself trains on the raw input and leaves the declaration inert.
    """
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    owner = next(k for k in type(self).__mro__ if "train_step" in k.__dict__)
    return owner is BaseTrainingStrategy or bool(
        owner.__dict__.get("applies_pre_model")
        or owner.__dict__.get("delegates_to_base_train_step")
    )


def validation_emits_rung_keys_only(cls, config: object) -> bool:
    """Whether validation writes ``val_<m>_<R>x`` / ``_mean`` and never the bare ``val_<m>``."""
    return False


def converts_loader_target(cls, config: object) -> bool:
    """Whether this strategy's loss converts the loader's target to its own domain itself.

    ``train_step`` applies a declared ``pre_loss_target`` before the loss, so a chain on
    such a strategy transforms the target twice (a second inverse FFT of an image).
    """
    return False


def validation_applies_declared_chains(self) -> bool:
    """Whether the validation step this instance runs grades what ``train_step`` fits.

    The default ``MetricsMixin.validation_step`` applies ``pre_model`` and
    ``pre_loss_target`` exactly where ``base.train_step`` does, so it is symmetric
    only while ``base.train_step`` is the training path. A ``train_step`` override
    applies its chains its own way, which the default cannot mirror; such a class
    overrides this method beside its own pairing (CycleBloch). A class with its own
    validation step decides for itself. A class whose training
    generator call differs from the default's (``default_validation_mirrors_training``)
    is refused as well: the chains alone do not make its validation the same function.
    """
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    val_owner = next(k for k in type(self).__mro__ if "validation_step" in k.__dict__)
    if val_owner is not MetricsMixin:
        return True
    if not self.default_validation_mirrors_training:
        return False
    train_owner = next(k for k in type(self).__mro__ if "train_step" in k.__dict__)
    return train_owner is BaseTrainingStrategy or bool(
        train_owner.__dict__.get("delegates_to_base_train_step")
    )


def applies_declared_post_model(self) -> bool:
    """Whether every method the generator output passes through applies ``post_model``.

    Like :meth:`applies_declared_target_chain`, the claim belongs to the class that
    defines each method, so an override cannot inherit it.
    """
    for name in self._POST_MODEL_METHODS:
        owner = next((k for k in type(self).__mro__ if name in k.__dict__), None)
        if owner is None or not owner.__dict__.get("applies_post_model"):
            return False
    return True


def builds_own_model_input(self) -> bool:
    """Whether this strategy constructs the generator input itself (read once per instance)."""
    cached = vars(self).get("_builds_own_model_input")
    if cached is None:
        cached = type(self).builds_own_model_input_for(self.config)
        self._builds_own_model_input = cached
    return cached


def builds_own_model_input_for(cls, config: Any) -> bool:
    """Whether this strategy, on ``config``, constructs the generator input itself.

    A classmethod so the audit reads the answer the train step acts on without
    building the strategy; a strategy whose answer depends on its configuration
    overrides this. Solvers around the network (``physics.solvers``) build its input from
    the batch's k-space, whatever the strategy.
    """
    return cls.synthesises_model_input or declares_seats(config)


def reaches_base_width_guard(cls) -> bool:
    """Whether the ``train_step`` this class runs is ``base.train_step`` on every path."""
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    owner = next(k for k in cls.__mro__ if "train_step" in k.__dict__)
    return owner is BaseTrainingStrategy or bool(owner.__dict__.get("delegates_to_base_train_step"))


def target_width_guard_deferral(cls, config: Any) -> str | None:
    """Why ``train_step``'s ``out_channels``-vs-target width guard defers on ``config``.

    ``None`` means the guard raises on a width mismatch. The one owner of the guard's
    exemptions: ``train_step`` and the audit's ``pre_loss_target_channel_resolution``
    both read it.
    """
    if cls.builds_own_model_input_for(config):
        return f"{cls.__name__} builds its own model input"
    if config.model.model_type == "evidential_unet":
        return "model_type='evidential_unet' emits distribution parameters per target channel"
    if cls.predicts_distribution_params:
        return f"{cls.__name__} declares predicts_distribution_params"
    if cls.renders_target_series:
        return f"{cls.__name__} declares renders_target_series"
    return None


def resolve_inference_family(cls, config: object) -> str | None:
    """The inference family for ``config``; a strategy serving several overrides this."""
    return cls.inference_family


def resolve_paradigm(cls, config: object) -> str | None:
    """The paradigm for ``config``; a strategy whose paradigm depends on config overrides this."""
    return cls.capabilities.paradigm


def resolve_inference_requirement(cls, config: object) -> str | None:
    """Why ``infer`` cannot serve ``config`` when no family resolves; config-dependent ones override."""
    return cls.inference_requires


def standalone_infer_blocker(cls, config: object) -> str | None:
    """Why ``infer`` cannot serve this arm, or ``None``.

    A strategy that builds the network input in its own step (``A^H y`` from a
    mask, a measurement and coil maps) names it here; ``infer`` has no such
    builder and would feed the raw file to the model. Neither has it what the solvers of
    ``physics.solvers`` read.
    """
    if declares_seats(config):
        return (
            "the solvers of physics.solvers read the batch's mask, coil maps or arrays, and infer "
            "hands the model the file alone; score the arm with train --validate-only"
        )
    return None


def held_out_level_blocker(cls, config: object, kind: HeldOutLevelKind) -> str | None:
    """Why this strategy cannot produce held-out ``kind`` levels for ``config``, or None.

    The validation twin needs no operator of the strategy's own: the seam corrupts the
    loaded input, so it is served wherever validation scores that input.
    """
    if kind is not HeldOutLevelKind.VALIDATION_TWIN:
        return f"{cls.__name__} has no held-out {kind} operator"
    if not cls.validation_feeds_loaded_input:
        return (
            f"{cls.__name__}.validation_step does not score the loaded input, so a twin "
            "applied to it would change nothing the step grades"
        )
    if getattr(cls, "validation_reads_context_measurement", False):
        return (
            f"{cls.__name__} reads its measurement from the batch context, so a "
            "corrupted input tensor would be ignored"
        )
    return None


def hallucination_test_blocker(cls, config: object) -> str | None:
    """Why validation never computes ``validation.gates.hallucination_test``, or None."""
    return f"{cls.__name__}'s validation does not compute it"


def held_out_level(self, kind: HeldOutLevelKind, level: float) -> Any:
    """Hold the operator for ``kind`` at ``level``; a strategy that serves ``kind`` overrides."""
    raise NotImplementedError(f"{type(self).__name__} has no held-out {kind} operator")
