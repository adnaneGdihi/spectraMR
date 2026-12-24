"""Per-strategy default HPO search spaces over 1.0 dotted paths: the one owner of the tuning table.

A strategy's space is the shared core plus the families its class belongs to. Each row says which
class predicate reads the knob (``family``) and which switch must be on for the read to happen
(``gate``): a search over a gated-off knob is a silent no-op, so a default space omits it and an
explicit search of it raises (see ``hpo_validation``). Ranges are justified in the PR that added them.

Strategy-specific ``training.<block>`` knobs are deliberately absent: no ownership oracle covers them
beyond ``STRATEGY_BLOCKS``, and a range with no defensible default would be a guess.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter

from spectramr.config.schemas.hpo_study import ParameterSpec

Gate = Callable[[Any], "str | None"]  # settings -> reason the knob is inactive, or None when read


_SPEC = TypeAdapter(ParameterSpec)


def spec(kind: str, *args: Any) -> Any:
    """A ``ParameterSpec`` from the compact row form used in ``KNOBS``."""
    if kind == "categorical":
        return _SPEC.validate_python({"dist": kind, "choices": list(args)})
    return _SPEC.validate_python({"dist": kind, "low": args[0], "high": args[1]})


@dataclass(frozen=True)
class Knob:
    path: str
    dist: Any  # a ParameterSpec
    family: str
    gate: Gate
    default: bool = True


def _always(_s: Any) -> str | None:
    return None


def _optimizer_accepts(kwarg: str) -> Gate:
    def gate(s: Any) -> str | None:
        from spectramr.infrastructure.training.optimizer_registry import accepted_optimizer_kwargs

        name = s.optimization.optimizer.type
        ok = kwarg in accepted_optimizer_kwargs(name)
        return None if ok else f"optimizer {name!r} takes no {kwarg!r}"

    return gate


def _flag(dotted: str, why: str) -> Gate:
    def gate(s: Any) -> str | None:
        node: Any = s
        for part in dotted.split("."):
            node = getattr(node, part, None)
        return None if node else why

    return gate


def _all(*gates: Gate) -> Gate:
    def gate(s: Any) -> str | None:
        return next((r for r in (g(s) for g in gates) if r), None)

    return gate


def _declared(dotted: str) -> Gate:
    def gate(s: Any) -> str | None:
        node: Any = s
        for part in dotted.split("."):
            node = getattr(node, part, None)
        return None if node is not None else f"{dotted} is not declared by the arm"

    return gate


def _loss_entry(section: str, name: str) -> Gate:
    def gate(s: Any) -> str | None:
        entries = getattr(s.losses, section, None) or []
        ok = any(getattr(e, "name", None) == name and getattr(e, "enabled", True) for e in entries)
        return None if ok else f"losses.{section} declares no enabled {name!r} entry"

    return gate


_ADV = _flag("losses.gan.enable_adversarial", "losses.gan.enable_adversarial is false")
_GP = _all(_ADV, _flag("losses.gan.enable_gradient_penalty", "enable_gradient_penalty is false"))
_DIFF = _declared("training.diffusion")
_W = "image_losses"

KNOBS: tuple[Knob, ...] = (
    Knob("optimization.optimizer.learning_rate", spec("loguniform", 1e-6, 1e-3), "core", _always),
    Knob(
        "optimization.optimizer.weight_decay",
        spec("loguniform", 1e-7, 1e-2),
        "core",
        _optimizer_accepts("weight_decay"),
    ),
    Knob(
        "optimization.optimizer.beta1",
        spec("uniform", 0.5, 0.95),
        "core",
        _optimizer_accepts("betas"),
    ),
    Knob(
        "optimization.optimizer.beta2",
        spec("uniform", 0.98, 0.9999),
        "core",
        _optimizer_accepts("betas"),
    ),
    Knob(
        "optimization.warmup_steps",
        spec("int_uniform", 100, 2000),
        "core",
        _flag(
            "optimization.warmup_steps",
            "the arm runs no LR warmup (optimization.warmup_steps is 0)",
        ),
    ),
    Knob(
        "optimization.gradient.clip.value",
        spec("loguniform", 0.1, 10.0),
        "core",
        _flag("optimization.gradient.clip.enabled", "optimization.gradient.clip.enabled is false"),
    ),
    Knob(
        "ema.decay",
        spec("uniform", 0.99, 0.9999),
        "core",
        _flag("ema.enabled", "ema.enabled is false"),
    ),
    Knob(
        "data.loader.batch_size", spec("categorical", 2, 4, 8, 16), "core", _always, default=False
    ),
    Knob("losses.gan.lambda_adv", spec("loguniform", 0.01, 10.0), "adversarial", _ADV),
    Knob("losses.gan.lambda_gp", spec("loguniform", 1.0, 30.0), "adversarial", _GP),
    Knob(
        "optimization.optimizer.generator_learning_rate",
        spec("loguniform", 1e-5, 1e-3),
        "adversarial",
        _all(_ADV, _declared("optimization.optimizer.generator_learning_rate")),
    ),
    Knob(
        "optimization.optimizer.discriminator_learning_rate",
        spec("loguniform", 1e-5, 1e-3),
        "adversarial",
        _all(_ADV, _declared("optimization.optimizer.discriminator_learning_rate")),
    ),
    Knob("training.diffusion.timesteps", spec("categorical", 250, 500, 1000), "diffusion", _DIFF),
    Knob(
        "training.diffusion.noise_schedule",
        spec("categorical", "linear", "cosine"),
        "diffusion",
        _DIFF,
    ),
    Knob("training.diffusion.cond_drop_prob", spec("uniform", 0.0, 0.3), "diffusion", _DIFF),
    Knob("training.diffusion.guidance_scale", spec("uniform", 1.0, 10.0), "diffusion", _DIFF),
    Knob(
        f"losses.{_W}[name=kl].weight", spec("loguniform", 1e-5, 1e-1), "vae", _loss_entry(_W, "kl")
    ),
    Knob(
        f"losses.{_W}[name=vq].weight",
        spec("loguniform", 0.1, 10.0),
        "vqvae",
        _loss_entry(_W, "vq"),
    ),
)

KNOBS_BY_PATH: dict[str, Knob] = {k.path: k for k in KNOBS}


def _adversarial(cls: type) -> bool:
    from spectramr.infrastructure.training.strategies.mixins.adversarial import AdversarialMixin

    return issubclass(cls, AdversarialMixin)


def _diffusion(cls: type) -> bool:
    from spectramr.models.generators.mixins.diffusion import DiffusionMixin

    prefix = "spectramr.infrastructure.training.strategies.diffusion"
    return issubclass(cls, DiffusionMixin) or any(
        c.__module__.startswith(prefix) for c in cls.__mro__
    )


def _vae(cls: type) -> bool:
    from spectramr.infrastructure.training.strategies.vae import VAETrainingStrategy

    return issubclass(cls, VAETrainingStrategy)


def _vqvae(cls: type) -> bool:
    from spectramr.infrastructure.training.strategies.vae import VQVAETrainingStrategy

    return issubclass(cls, VQVAETrainingStrategy)


#: family name -> class predicate; a Knob whose family is not here raises KeyError.
FAMILIES: dict[str, Callable[[type], bool]] = {
    "core": lambda _cls: True,
    "adversarial": _adversarial,
    "diffusion": _diffusion,
    "vae": _vae,
    "vqvae": _vqvae,
}


def family_applies(family: str, strategy_cls: type) -> bool:
    return FAMILIES[family](strategy_cls)


def resolve_strategy_class(settings: Any) -> type:
    """The strategy class the arm trains with, resolved by the production factory."""
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    return TrainingStrategyFactory().get_strategy_class(settings)


def inactive_reason(knob: Knob, settings: Any, strategy_cls: type) -> str | None:
    """Why searching ``knob`` would be a no-op for this arm, or ``None`` when it is read."""
    if not family_applies(knob.family, strategy_cls):
        return f"{strategy_cls.__name__} is not in the {knob.family!r} family that reads it"
    return knob.gate(settings)


def default_space(settings: Any, strategy_cls: type | None = None) -> dict[str, Any]:
    """Path -> distribution tuple for every default knob the arm's strategy reads right now."""
    cls = strategy_cls or resolve_strategy_class(settings)
    return {
        k.path: k.dist for k in KNOBS if k.default and inactive_reason(k, settings, cls) is None
    }
