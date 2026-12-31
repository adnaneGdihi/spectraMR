"""The ways to turn a 3 T brain into a 64 mT one, chosen by name.

``physics`` is the fitted chain and the default. ``histogram`` maps the grey values. ``gan``,
``diffusion`` and ``unrolled`` are networks the user trains (``exp_qm_06a`` to ``06c``) and gives as
a checkpoint per contrast.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, cast

import torch

from spectramr.config.schemas.training.learned_step import LEARNED_CONVERTERS, LearnedStepConfig
from spectramr.infrastructure.physics.low_field.convert import ProvidingStep
from spectramr.infrastructure.physics.low_field.histogram import HistogramStep
from spectramr.infrastructure.physics.low_field.protocols import LowFieldProtocol
from spectramr.infrastructure.training.learned_step import build_learned_step

__all__ = ["CONVERTERS", "build_converter"]

#: ``build(protocol, contrasts, settings, device)`` -> a step per contrast; ``None``: the fitted chain.
Builder = Callable[..., dict[str, ProvidingStep] | None]
Settings = Mapping[str, Mapping[str, Any]]


def _refuse_settings(name: str, settings: Settings) -> None:
    if settings:
        raise ValueError(f"converter {name!r} has no weights: drop the checkpoint and its settings")


def _physics(
    _protocol: LowFieldProtocol, _contrasts: Sequence[str], settings: Settings, _device: Any
) -> None:
    _refuse_settings("physics", settings)


def _histogram(
    protocol: LowFieldProtocol, contrasts: Sequence[str], settings: Settings, _device: Any
) -> dict[str, ProvidingStep]:
    _refuse_settings("histogram", settings)
    return cast("dict[str, ProvidingStep]", {c: HistogramStep(protocol, c) for c in contrasts})


def _learned(name: str) -> Builder:
    def build(
        protocol: LowFieldProtocol,
        contrasts: Sequence[str],
        settings: Settings,
        device: torch.device,
    ) -> dict[str, ProvidingStep]:
        _refuse_contrasts(name, contrasts, settings)
        steps = {}
        for contrast in contrasts:
            step = build_learned_step(
                LearnedStepConfig(
                    **cast(dict[str, Any], {"converter": name, **settings[contrast]})
                ),
                device,
            )
            step.refuse_use(contrast=contrast, protocol=protocol.name)
            steps[contrast] = step
        return steps

    return build


def _refuse_contrasts(name: str, contrasts: Iterable[str], settings: Settings) -> None:
    missing = [c for c in contrasts if not settings.get(c, {}).get("checkpoint")]
    extra = sorted(set(settings) - set(contrasts))
    if missing or extra:
        raise ValueError(
            f"converter {name!r} needs one checkpoint for each converted contrast: "
            f"missing {missing}, not converted {extra}"
        )


CONVERTERS: dict[str, Builder] = {
    "physics": _physics,
    "histogram": _histogram,
    **{name: _learned(name) for name in LEARNED_CONVERTERS},
}


def build_converter(
    name: str,
    protocol: LowFieldProtocol,
    contrasts: Sequence[str],
    settings: Settings,
    device: torch.device,
) -> dict[str, ProvidingStep] | None:
    """The steps of converter ``name``, one per contrast; ``settings[contrast]`` are its options.

    An unknown name, a missing checkpoint, and weights made for another converter, contrast or
    protocol raise.
    """
    if name not in CONVERTERS:
        raise ValueError(f"unknown converter {name!r}; known: {sorted(CONVERTERS)}")
    return CONVERTERS[name](protocol, contrasts, settings, device)
