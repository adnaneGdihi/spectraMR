"""Inference Strategy Factory

Factory for creating inference strategies based on configuration.
"""

import inspect
from typing import Any

import torch
from torch import nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference.base_inference_strategy import BaseInferenceStrategy
from spectramr.infrastructure.inference.cascaded_diffusion_inference_strategy import (
    CascadedDiffusionInferenceStrategy,
)
from spectramr.infrastructure.inference.cold_diffusion_inference_strategy import (
    ColdDiffusionInferenceStrategy,
)
from spectramr.infrastructure.inference.diffusion_inference_strategy import (
    DiffusionInferenceStrategy,
)
from spectramr.infrastructure.inference.disentangled_inference_strategy import (
    DisentangledInferenceStrategy,
)
from spectramr.infrastructure.inference.domain_adaptation_inference_strategy import (
    DomainAdaptationInferenceStrategy,
)
from spectramr.infrastructure.inference.gan_inference_strategy import GANInferenceStrategy
from spectramr.infrastructure.inference.geomamba_ulf_inference_strategy import (
    GeoMambaULFInferenceStrategy,
)
from spectramr.infrastructure.inference.latent_diffusion_inference_strategy import (
    LatentDiffusionInferenceStrategy,
)
from spectramr.infrastructure.inference.latent_gan_inference_strategy import (
    LatentGANInferenceStrategy,
)
from spectramr.infrastructure.inference.mae_inference_strategy import MAEInferenceStrategy
from spectramr.infrastructure.inference.multi_inference_strategy import (
    MultiInferenceStrategy,
)
from spectramr.infrastructure.inference.physics_driven_inference_strategy import (
    PhysicsDrivenInferenceStrategy,
)
from spectramr.infrastructure.inference.reconstruction_inference_strategy import (
    ReconstructionInferenceStrategy,
)
from spectramr.infrastructure.inference.segmentation_inference_strategy import (
    SegmentationInferenceStrategy,
)
from spectramr.infrastructure.inference.ssl_inference_strategy import SSLInferenceStrategy
from spectramr.infrastructure.inference.vae_inference_strategy import VAEInferenceStrategy
from spectramr.infrastructure.inference.vqvae_inference_strategy import VQVAEInferenceStrategy

#: Families whose inference strategy calls ``model(x)`` with the prepared input alone.
SINGLE_FORWARD_FAMILIES: frozenset[str] = frozenset({"reconstruction", "gan", "segmentation"})


def required_forward_arguments(model_cls: type) -> tuple[str, ...]:
    """Arguments of ``model_cls.forward`` a single-input call leaves unset.

    Everything after the first positional parameter that has no default: a second required
    positional, or a required keyword-only argument.
    """
    params = list(inspect.signature(model_cls.forward).parameters.values())[1:]
    positional = [
        p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    missing = [p.name for p in positional[1:] if p.default is p.empty]
    if not positional and not any(p.kind is p.VAR_POSITIONAL for p in params):
        missing.insert(0, "<an input tensor>")
    missing += [p.name for p in params if p.kind is p.KEYWORD_ONLY and p.default is p.empty]
    return tuple(missing)


def _refuse_unsatisfiable_single_forward(config: Any, strategy_cls: type, family: str) -> None:
    """Raise when ``family`` calls ``model(x)`` and the arm's generator needs more than ``x``."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    model_type = getattr(getattr(config, "model", None), "model_type", None)
    entry = MODEL_REGISTRY.get(str(model_type))
    if entry is None:  # built by a factory handler, not the registry: the forward itself speaks
        return
    model_cls = entry["class"]
    if not inspect.isclass(model_cls):
        return
    missing = required_forward_arguments(model_cls)
    if missing:
        raise ConfigurationError(
            f"infer cannot serve {strategy_cls.__name__} with model {model_type!r}: its "
            f"{family!r} inference calls the generator with the input alone, but "
            f"{model_cls.__name__}.forward also requires {list(missing)}."
        )


def resolve_inference_family(config: Any, *, own_forward: bool = False) -> str:
    """The inference family of ``config``, read from the training strategy class it resolves to.

    One owner: the class ``TrainingStrategyFactory`` builds for the arm declares the family
    (``BaseTrainingStrategy.resolve_inference_family``). A strategy that declares none is
    refused with what its validation forward needs; a plain forward through another
    paradigm's sampler is never a default. ``own_forward``: the caller calls the network itself with
    everything it needs, so a forward of more than one input is not refused.
    """
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    scoring = getattr(getattr(config, "validation", None), "scoring", None)
    if getattr(scoring, "test_time_optimization", None) is not None:
        raise ConfigurationError(
            "infer cannot reproduce validation.scoring.test_time_optimization: the refinement "
            "reads the validation batch's measurement, mask and coil maps, which infer does not "
            "have. Score it through validation."
        )
    strategy_cls = TrainingStrategyFactory().get_strategy_class(config)
    family = strategy_cls.resolve_inference_family(config)
    if family is None:
        needs = strategy_cls.resolve_inference_requirement(config)
        if needs:
            raise ConfigurationError(
                f"infer cannot serve {strategy_cls.__name__}: {needs} Score it through validation."
            )
        raise ConfigurationError(
            f"infer cannot serve {strategy_cls.__name__}: it declares no inference family. "
            "Set `inference_family` on the strategy class to the inference strategy that "
            "reproduces its validation forward, or `inference_requires` to what it needs."
        )
    if family in SINGLE_FORWARD_FAMILIES and not own_forward:
        _refuse_unsatisfiable_single_forward(config, strategy_cls, family)
    return family


class InferenceStrategyFactory:
    """Builds the inference strategy named by :func:`resolve_inference_family`."""

    @staticmethod
    def create(
        model: nn.Module,
        device: torch.device,
        config: dict[str, Any],
        strategy_type: str,
        *,
        output_domain: str | None = None,
    ) -> BaseInferenceStrategy:
        """Create the inference strategy ``strategy_type`` names.

        Args:
            model: The trained model
            device: Device to run on
            config: Configuration dictionary
            strategy_type: The family from :func:`resolve_inference_family`
            output_domain: The generator's output domain (``infer_output_domain``)

        Returns:
            Instantiated inference strategy
        """
        strategy_map = {
            "gan": GANInferenceStrategy,
            "diffusion": DiffusionInferenceStrategy,
            "cold_diffusion": ColdDiffusionInferenceStrategy,
            "cascaded_diffusion": CascadedDiffusionInferenceStrategy,
            "reconstruction": ReconstructionInferenceStrategy,
            "vae": VAEInferenceStrategy,
            "vqvae": VQVAEInferenceStrategy,
            "domain_adaptation": DomainAdaptationInferenceStrategy,
            "latent_gan": LatentGANInferenceStrategy,
            "latent_diffusion": LatentDiffusionInferenceStrategy,
            "mae": MAEInferenceStrategy,
            "disentangled": DisentangledInferenceStrategy,
            "physics_driven": PhysicsDrivenInferenceStrategy,
            "geomamba_ulf": GeoMambaULFInferenceStrategy,
            "ssl": SSLInferenceStrategy,
            "segmentation": SegmentationInferenceStrategy,
            "multi": MultiInferenceStrategy,
        }

        key = strategy_type.lower()
        strategy_class = strategy_map.get(key)
        if strategy_class is None:
            # CLAUDE.md pitfall #9: never silently fall back to a
            # different paradigm. Earlier this defaulted to
            # ReconstructionInferenceStrategy, masking typos in
            # ``strategy_type`` and producing wrong reconstructions
            # without warning. See TODO/audit/17_remaining_infrastructure.md F1.
            raise ValueError(
                f"Unknown inference strategy_type {strategy_type!r}. "
                f"Known types: {sorted(strategy_map)}. If you intended "
                f"a custom strategy, register it in "
                f"src/infrastructure/inference/inference_factory.py."
            )

        return strategy_class(model, device, config, output_domain=output_domain)
