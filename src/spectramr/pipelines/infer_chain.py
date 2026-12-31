"""An ordered chain of trained stages at inference (``--chain``): each stage's arm, checkpoint and
inference strategy are its own, and the hand-off is the one ``training.multi`` trains with."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.inference_chain import (
    ChainStageConfig,
    InferenceChainConfig,
    read_chain,
)
from spectramr.config.settings import TrainingSettings
from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    AdapterChainBuilder,
    apply_pre_model,
)
from spectramr.infrastructure.inference.inference_factory import (
    SINGLE_FORWARD_FAMILIES,
    resolve_inference_family,
)
from spectramr.infrastructure.inference.measured_objective import (
    MeasuredObjective,
    refuse_unadaptable,
)
from spectramr.infrastructure.training.strategies.pipeline_handoff import hand_off
from spectramr.infrastructure.training.utils.domain_inference import (
    loader_serves_kspace,
    resolve_output_domain,
)
from spectramr.infrastructure.validation.inference_settings import (
    _describe_inference_source,
    resolve_inference_settings,
)
from spectramr.pipelines.infer_model import LoadedModel, refuse_unserved_at_predict
from spectramr.pipelines.infer_session import serves_sessions

logger = logging.getLogger(__name__)

__all__ = [
    "ChainStage",
    "LoadedChain",
    "check_chain",
    "open_chain",
    "refuse_beside_chain",
    "resolve_chain",
]

#: The per-batch forward of one arm, as ``pipelines.infer`` builds it.
Predict = Callable[[torch.Tensor, Mapping[str, Any]], torch.Tensor]


@dataclass(frozen=True)
class ChainStage:
    """One stage with its settings and where they came from."""

    declared: ChainStageConfig
    config: TrainingSettings
    source: Mapping[str, Any]
    loaded: LoadedModel | None = None

    @property
    def opened(self) -> LoadedModel:
        if self.loaded is None:
            raise ConfigurationError(f"chain stage {self.declared.name!r} was not opened")
        return self.loaded

    def stamp(self) -> dict[str, Any]:
        return {
            "name": self.declared.name,
            "checkpoint": str(self.declared.checkpoint),
            "part": self.declared.part,
            "model_type": self.config.model.model_type,
            "input_domain": self.declared.input_domain,
            "output_domain": self.declared.output_domain,
            "config_source": dict(self.source),
        }


@dataclass(frozen=True)
class LoadedChain:
    stages: tuple[ChainStage, ...]

    @property
    def first(self) -> ChainStage:
        return self.stages[0]

    @property
    def last(self) -> ChainStage:
        return self.stages[-1]

    def predictor(self, build: Callable[[ChainStage, bool], Predict]) -> Predict:
        """The chain's forward. ``build(stage, written)`` makes the forward of one stage; only the
        last stage's output is written. The first stage's ``pre_model`` chain has run before it, a
        later stage's runs on the output it is handed."""
        forwards = {s.declared.name: build(s, s is self.last) for s in self.stages}
        adapters = {
            s.declared.name: AdapterChainBuilder(s.config.adapters).build() for s in self.stages[1:]
        }

        def predict(x: torch.Tensor, batch: Mapping[str, Any]) -> torch.Tensor:
            def forward(name: str, value: torch.Tensor) -> torch.Tensor:
                if name in adapters:
                    value = apply_pre_model(adapters[name], value)
                return forwards[name](value, batch)

            return hand_off(x, forwards, forward)[0]

        return predict

    def stamp(self, adapted: Mapping[str, MeasuredObjective]) -> list[dict[str, Any]]:
        """One row a stage; ``adapted``: by name, the stages that were adapted to their inputs."""
        rows = [s.stamp() for s in self.stages]
        for row in rows:
            if (own := adapted.get(row["name"])) is not None:
                row["adaptation"] = own.adapter.provenance()
        return rows


def resolve_chain(
    chain: InferenceChainConfig, first: TrainingSettings | None = None
) -> LoadedChain:
    """The stages with their settings, checked against each other; no weight is read.

    ``first``: the first stage's settings when the caller has resolved them already.
    """
    stages = []
    for at, declared in enumerate(chain.stages):
        where = (declared.config, declared.checkpoint, declared.from_yaml)
        if at == 0 and first is not None:
            config, source = first, _describe_inference_source(*where)
        else:
            config, source = resolve_inference_settings(*where[:2], from_yaml=where[2])
        stages.append(ChainStage(declared, config, source))
    found = LoadedChain(tuple(stages))
    check_chain(found)
    return found


def refuse_beside_chain(**given: Any) -> None:
    """Raise for an option of a single arm beside a chain."""
    if set_ := [name for name, value in given.items() if value is not None]:
        raise ConfigurationError(
            f"{', '.join(set_)} is of a single arm, and a chain was given; adaptation is declared "
            "on a stage of the chain file (adapt)"
        )


def check_chain(chain: LoadedChain) -> None:
    """Refuse a chain whose stages do not fit together, or a stage a chain cannot hold."""
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()
    for stage in chain.stages:
        _check_stage(stage, chain.first.config)
    for before, after in zip(chain.stages, chain.stages[1:], strict=False):
        plans = [NormalizationPlan.from_config(s.config) for s in (before, after)]
        if (plans[0].kspace, plans[0].image) != (plans[1].kspace, plans[1].image):
            raise ConfigurationError(
                f"chain: {before.declared.name!r} and {after.declared.name!r} normalize their data "
                "differently (data.processing), so the second would read units it was not trained on"
            )
        coils = [_coil_input(s.config) for s in (before, after)]
        if coils[0] != coils[1]:
            raise ConfigurationError(
                f"chain: {before.declared.name!r} and {after.declared.name!r} read different coils "
                f"(data.coils): {coils[0]} and {coils[1]}"
            )
        made, taken = before.config.model.out_channels, after.config.model.in_channels
        pre_model = AdapterChainBuilder(after.config.adapters).build().get("pre_model")
        if not pre_model and None not in (made, taken) and made != taken:
            raise ConfigurationError(
                f"chain: {before.declared.name!r} returns {made} channel(s) and "
                f"{after.declared.name!r} takes {taken}"
            )


def _coil_input(config: TrainingSettings) -> dict[str, Any]:
    """The settings of ``data.coils`` that change the measured coils an evaluation loader serves."""
    coils = config.data.coils
    keep = None if coils.eval_keep is None else sorted(coils.eval_keep)
    return {"whitening": coils.whitening.model_dump(), "eval_keep": keep}


def _check_stage(stage: ChainStage, first: TrainingSettings) -> None:
    config, declared = stage.config, stage.declared
    where = f"chain stage {declared.name!r}"
    if serves_sessions(config):
        raise ConfigurationError(f"{where} maps multi-contrast sessions, which no stage returns")
    if (config.training.multi is not None) and declared.part is None:
        raise ConfigurationError(
            f"{where} is a training.multi run: give one stage of it as part: stage:<name>, with "
            "config the YAML of that stage's arm"
        )
    family = resolve_inference_family(config)
    if family not in SINGLE_FORWARD_FAMILIES:
        raise ConfigurationError(
            f"{where}: a chain holds networks of one forward pass, not the {family!r} inference"
        )
    if AdapterChainBuilder(config.adapters).build().get("post_model"):
        raise ConfigurationError(f"{where}: adapters.post_model is not served in a chain")
    served = "kspace" if loader_serves_kspace(config) else "image"
    returned = resolve_output_domain(config).domain
    for side, asked, found in (
        ("input_domain", declared.input_domain, served),
        ("output_domain", declared.output_domain, returned),
    ):
        if asked != found:
            raise ConfigurationError(
                f"{where}: {side} is declared {asked}, and its settings say {found} "
                "(data.domain.output for the input, model.target_domain for the output)"
            )
    if declared.adapt is not None:
        refuse_unadaptable(config, family, declared.adapt, measured=first)


def open_chain(
    chain: LoadedChain, open_stage: Callable[..., LoadedModel], device: torch.device
) -> LoadedChain:
    """``chain`` with every stage's weights loaded by ``open_stage(settings, checkpoint, device,
    part=)``."""
    stages = []
    for stage in chain.stages:
        declared = stage.declared
        loaded = open_stage(stage.config, Path(declared.checkpoint), device, part=declared.part)
        if loaded.gate is not None or getattr(loaded.strategy, "owns_kspace_normalization", False):
            raise ConfigurationError(
                f"chain stage {declared.name!r}: an OOD gate and a strategy that inverts the "
                "k-space normalization itself are not served in a chain"
            )
        try:
            refuse_unserved_at_predict(stage.config, loaded.strategy, None)
        except ConfigurationError as exc:
            raise ConfigurationError(f"chain stage {declared.name!r}: {exc}") from exc
        logger.info("[chain] stage %s: %s", declared.name, declared.checkpoint)
        stages.append(ChainStage(declared, stage.config, stage.source, loaded))
    return LoadedChain(tuple(stages))


def begin_chain_run(
    path: Path, device: str | None, begin_run: Callable[..., Any], *, pipeline: str
) -> tuple[TrainingSettings, Any, LoadedChain]:
    """``(settings of the first stage, device, opened chain)`` of the chain file ``path``: every
    stage's settings are checked before any weight is read. ``begin_run`` is
    ``main.begin_inference_run``, handed in because pipelines do not import the entry point."""
    # Function-local: ``infer`` imports this module.
    from spectramr.pipelines.infer import open_model

    chain = read_chain(path)
    first = chain.stages[0]
    settings, found = begin_run(
        first.config, device, pipeline=pipeline, checkpoint_path=first.checkpoint,
        from_yaml=first.from_yaml,
    )  # fmt: skip
    return settings, found, open_chain(resolve_chain(chain, settings), open_model, found)
