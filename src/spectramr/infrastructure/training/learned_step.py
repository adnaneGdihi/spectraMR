"""Run a frozen, registry-built network as one step of a degradation or conversion chain."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from spectramr.config.schemas.training.learned_step import LearnedStepConfig
from spectramr.core.rank_select import kth_scalar
from spectramr.core.seeding import generator_from_seed
from spectramr.infrastructure.checkpointing.frozen import FrozenWeights, load_frozen
from spectramr.models.constructor_schema import class_constructor_schema
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import get_model_class

__all__ = ["STEP_RUNNERS", "LearnedStep", "build_learned_step", "register_step_runner"]

#: ``runner(model, x, generator, **runner_kwargs)`` on a ``[B, 1, H, W]`` batch in [0, 1].
Runner = Callable[..., torch.Tensor]
STEP_RUNNERS: dict[str, tuple[Runner, frozenset[str]]] = {}
_USE = ("converter", "contrast", "protocol")


def register_step_runner(name: str, *arguments: str) -> Callable[[Runner], Runner]:
    """Register how a kind of network is run; ``arguments`` are its required ``runner_kwargs``."""

    def add(fn: Runner) -> Runner:
        STEP_RUNNERS[name] = (fn, frozenset(arguments))
        return fn

    return add


@register_step_runner("forward")
def _forward(model: nn.Module, x: torch.Tensor, _generator: torch.Generator) -> torch.Tensor:
    return model(x)


@register_step_runner("field_bridge", "source_t", "target_t", "n_steps", "sigma_bridge")
def _field_bridge(
    model: nn.Module, x: torch.Tensor, generator: torch.Generator,
    *, source_t: float, target_t: float, n_steps: float, sigma_bridge: float,
) -> torch.Tensor:  # fmt: skip
    from spectramr.infrastructure.training.strategies.field_bridge_strategy import bridge_sample

    return bridge_sample(
        model, x, source_t, target_t, int(n_steps), sigma_bridge, generator=generator
    )


class LearnedStep:
    """``[S, H, W]`` magnitude in, the network's image of it out, on the input's intensity scale."""

    def __init__(self, config: LearnedStepConfig, model: nn.Module, frozen: FrozenWeights) -> None:
        if config.runner not in STEP_RUNNERS:
            raise ValueError(f"runner {config.runner!r} is not one of {sorted(STEP_RUNNERS)}")
        self._runner, wanted = STEP_RUNNERS[config.runner]
        if set(config.runner_kwargs) != wanted:
            raise ValueError(
                f"runner {config.runner!r} takes runner_kwargs {sorted(wanted)}; "
                f"got {sorted(config.runner_kwargs)}"
            )
        self.config, self.model, self.frozen = config, model, frozen
        #: What the weights are for: the config's word, or the record's.
        self._use = {k: getattr(config, k) or frozen.about.get(k) for k in _USE}

    def refuse_use(self, *, contrast: str, protocol: str | None = None) -> None:
        """Raise unless the weights are for ``contrast`` and, where one is given, ``protocol``."""
        for key, wanted in (("contrast", contrast), ("protocol", protocol)):
            if wanted is None:
                continue
            if (use := self._use[key]) is None:
                raise ValueError(
                    f"{Path(self.frozen.source).name} does not say which {key} it is for: write "
                    f"it with its record, or declare `{key}`"
                )
            if use.casefold() != wanted.casefold():
                raise ValueError(
                    f"{Path(self.frozen.source).name} is for {key} {self._use[key]!r}, not {wanted!r}"
                )

    @property
    def provides(self) -> tuple[str, ...]:
        return tuple(self.config.provides)

    def refuse_people(self, people: Iterable[str], *, use: str) -> None:
        self.frozen.refuse_people(people, use=use)

    @torch.no_grad()
    def __call__(
        self, volume: torch.Tensor, *, seed: int, brain: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Runs on the model's device and returns on the volume's; ``seed`` feeds the runner.

        ``brain`` serves the converters that need a mask; a network reads the image alone.
        """
        if volume.dim() != 3 or volume.is_complex():
            raise ValueError(f"a learned step takes a real [S, H, W]; got {tuple(volume.shape)}")
        device = next(self.model.parameters()).device
        x = volume.to(device, torch.float32).clamp_min(0.0)
        scale = _percentile(x, self.config.percentile)
        x = (x / scale).clamp_max(1.0)[:, None]
        generator = generator_from_seed(seed, device)
        parts = [
            self._runner(self.model, part, generator, **self.config.runner_kwargs)
            for part in x.split(self.config.batch_size)
        ]
        out = torch.cat(parts)
        if out.shape != x.shape:
            raise ValueError(
                f"{self.config.model} returned {tuple(out.shape)} for {tuple(x.shape)}"
            )
        return (out[:, 0].float().clamp_min(0.0) * scale).to(volume.device)

    def stamp(self) -> dict[str, Any]:
        """What every output made with this step carries."""
        keep = ("model", "model_kwargs", "provides", "runner", "runner_kwargs", "percentile")
        return {"status": "SIMULATED", "step": self.config.model} | {
            k: getattr(self.config, k) for k in keep
        } | self._use | self.frozen.stamp()  # fmt: skip


def _percentile(x: torch.Tensor, percentile: float) -> float:
    flat = x.reshape(-1)
    k = max(1, min(flat.numel(), round(percentile / 100.0 * (flat.numel() - 1)) + 1))
    scale = kth_scalar(flat, k)
    if not scale > 0.0:
        raise ValueError(f"the {percentile}th percentile of the volume is 0: nothing to scale")
    return scale


def build_learned_step(config: LearnedStepConfig, device: torch.device) -> LearnedStep:
    """The declared network with its frozen weights on ``device``."""
    populate_model_registry()
    cls = get_model_class(config.model)
    schema = class_constructor_schema(cls)
    stray = [
        k for k in config.model_kwargs if not schema.uses_var_kwargs and not schema.declares(k)
    ]
    if stray:
        raise ValueError(f"{config.model} does not declare model_kwargs {stray}")
    model = cls(**config.model_kwargs)
    frozen = load_frozen(
        model, Path(config.checkpoint), config.part, device,
        training_people=config.training_people, sha256=config.sha256,
        about={k: getattr(config, k) for k in _USE},
    )  # fmt: skip
    return LearnedStep(config, model, frozen)
