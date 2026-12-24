"""Factory helpers for registered generators, discriminators, and more.

Validation and instantiation for the model families exposed through
``ModelFactory``; component-specific helpers delegate to
:func:`_create_registered_model`. Names are resolved by the registries.
"""

import inspect
import logging
from typing import Any, Optional, cast

import torch
from torch import nn

from spectramr.core.compute_device import resolve_torch_device
from spectramr.models.constants import DEFAULT_DIFFUSION_TIMESTEPS
from spectramr.models.constructor_filter import declared_constructor_kwargs
from spectramr.models.errors import ModelCreationError
from spectramr.models.factories.declared_dump import dump_declared

# NOTE (2026-07-02): the ``import spectramr.models.sota_registry`` block that
# lived here is gone — sota_registry is a deprecated no-op shim. SOTA models
# register via their own @register_model decorators, fired by
# ``spectramr.models.init_registry.populate_model_registry()``.
# Import diffusion implementations
# Presets imported from external file to reduce bloat
from spectramr.models.factories.presets import DIFFUSION_CONFIGS, DIFFUSION_PROCESSES
from spectramr.models.former_names import retired_model_hint
from spectramr.models.interfaces import IDiscriminator, IGenerator, IModel

#: Module logger; `_create_diffusion_model_internal` opens with `logger.debug`.
#: ruff had been reporting all five sites as F821 the whole time.
logger = logging.getLogger(__name__)


# Component classes for ModelFactory (inlined for consolidation)
class ModelRegistry:
    """Generator/discriminator view over ``MODEL_REGISTRY``, read live on every lookup.

    It held a copy taken at construction, so a model registered after a factory was cached
    (a plugin, or a stub) stayed invisible to it: a second name -> class table. Only names bound
    on this instance through ``register_*`` are stored here, and they shadow the global entry.
    """

    def __init__(self):
        # No try/except: a first-party registry that cannot import is a packaging bug (rule 3).
        import spectramr.models.registry as global_registry
        from spectramr.models.init_registry import populate_model_registry

        populate_model_registry()
        self._global = global_registry
        self._bound: dict[str, dict[str, type]] = {"generator": {}, "discriminator": {}}

    def _table(self, role: str) -> dict[str, type]:
        """Every name whose declared role is ``role`` (not a guess from its base classes, #1932)."""
        table = {
            name: meta["class"]
            for name, meta in self._global.MODEL_REGISTRY.items()
            if meta.get("class") is not None and (meta.get("role") == "discriminator") == (role == "discriminator")
        }
        other = self._bound["discriminator" if role == "generator" else "generator"]
        for name in other:
            table.pop(name, None)
        table.update(self._bound[role])
        return table

    def _lookup(self, role: str, name: str) -> type | None:
        for bound_role, bound in self._bound.items():
            if name in bound:
                return bound[name] if bound_role == role else None
        meta = self._global.MODEL_REGISTRY.get(name)
        if meta is None or meta.get("class") is None:
            return None
        is_disc = meta.get("role") == "discriminator"
        return meta["class"] if is_disc == (role == "discriminator") else None

    @property
    def _generators(self) -> dict[str, type]:
        return self._table("generator")

    @property
    def _discriminators(self) -> dict[str, type]:
        return self._table("discriminator")

    def register_generator(self, name: str, generator_class: type[IGenerator]) -> None:
        """Register a generator class."""
        self._bound["discriminator"].pop(name, None)
        self._bound["generator"][name] = generator_class

    def register_discriminator(self, name: str, discriminator_class: type[IDiscriminator]) -> None:
        """Register a discriminator class."""
        self._bound["generator"].pop(name, None)
        self._bound["discriminator"][name] = discriminator_class

    def has_generator(self, name: str) -> bool:
        """Check if a generator is registered."""
        return self._lookup("generator", name) is not None

    def has_discriminator(self, name: str) -> bool:
        """Check if a discriminator is registered."""
        return self._lookup("discriminator", name) is not None

    def bound_generator_class(self, name: str) -> type | None:
        """The class explicitly bound to ``name`` (shadowing the registry), else ``None``."""
        return self._bound["generator"].get(name)

    def get_generator_class(self, name: str) -> type | None:
        """Get a registered generator class."""
        return self._lookup("generator", name)

    def get_discriminator_class(self, name: str) -> type | None:
        """Get a registered discriminator class."""
        return self._lookup("discriminator", name)

    def get_available_generators(self) -> list[str]:
        """Get list of available generator names."""
        return list(self._generators)

    def get_available_discriminators(self) -> list[str]:
        """Get list of available discriminator names."""
        return list(self._discriminators)


_DIFFUSION_UNET_FILTER = {"acceleration_config", "features", "time_dim", "hidden_dims", "num_resblocks", "param_group"}


def _diffusion_unet_defaults() -> dict[str, Any]:
    return {
        "model_channels": 128,
        "channel_mult": (1, 2, 4, 8),
        "use_dense_skip": True,
        "dropout": 0.1,
        "output_activation": nn.Tanh(),
    }


class ParameterMapper:
    """Component for mapping parameters between different model types."""

    def __init__(self):
        self._model_specific_mappings: dict[str, dict[str, str]] = {}

        # The diffusion-denoiser UNet is the configurable UNet with these options on.
        self._model_default_kwargs = {
            "enhanced_deep_unet": _diffusion_unet_defaults
        }

        # Model-specific kwargs to filter (remove if present)
        self._model_filter_list = {
            "diffusion_sr": {
                "acceleration_config",
                "use_mc_dropout",
                "mc_dropout_p",
                "num_res_blocks",
                "attention_resolutions",
                "xdiffusion_latent_bridge",
                "latent_context_dim",
                "cross_domain_encoder",
                "chi_square_guidance",
                "num_heads",
                "input_type",
                "latent_dim",
                "image_size",
                "features",
                "feature_dim",
                "num_layers",
                "use_attention",
                "straight_path",
            },
            "diffusion_sr_generator": {
                "acceleration_config",
                "features",
                "feature_dim",
                "num_layers",
                "use_attention",
                "straight_path",
            },
            "rectified_flow": {
                "acceleration_config",
                "feature_dim",
                "num_layers",
                "use_attention",
                "straight_path",
            },
            "implicit_neural": {"pos_enc_levels", "features", "acceleration_config"},
            "unetr": {"features", "acceleration_config"},
            "unetr_generator": {"features", "acceleration_config"},
            "laplace_diffusion_generator": {"features", "acceleration_config"},
            "laplace_diffusion": {"features", "acceleration_config"},
            "rician_diffusion_generator": {"features", "acceleration_config"},
            "rician_diffusion": {"features", "acceleration_config"},
            "stable_diffusion_adapter": {"acceleration_config"},
            "score_based_diffusion": {
                "acceleration_config",
                "features",
                "score_matching",
            },
            "score_based_diffusion_generator": {
                "acceleration_config",
                "features",
                "score_matching",
            },
            "neural_ode": {
                "acceleration_config",
                "ode_solver",
                "latent_dim",
                "hidden_dim",
            },  # Filter hidden_dim if present
            "neural_ode_adaptive": {
                "hidden_dim",
                "in_channels",
                "out_channels",
                "acceleration_config",
            },
            "enhanced_unet": {
                "acceleration_config",
                "hidden_dim",
                "out_channels",
                "features",
                "num_layers",
                "solver",
                "rtol",
                "atol",
                "adaptive",
            },
            "enhanced_deep_unet": _DIFFUSION_UNET_FILTER,
            "latent_diffusion_sr": {
                "acceleration_config",
                "time_embedding_dim",
                "num_timesteps",
                "num_res_blocks",
                "attention_resolutions",
                "use_self_conditioning",
                "apply_latent_data_consistency",
                "kspace_operator",
                "mask_strategy",
                "consistency_start_step",
                "consistency_end_step",
                "consistency_schedule",
                "latent_consistency_weight",
                "reencode_after_consistency",
                "ema_decay",
                "ema_update_every",
                "input_type",
                "latent_dim",
            },
            "vit_kan": {
                "acceleration_config",
                "num_classes",
                "dropout_prob",
                "attention_dropout_prob",
                "use_cls_token",
                "use_mean_pooling",
                "use_stochastic_depth",
                "stochastic_depth_prob",
                "num_res_blocks",
                "use_mc_dropout",
                "mc_dropout_p",
                "attention_resolutions",
                "xdiffusion_latent_bridge",
                "latent_context_dim",
                "cross_domain_encoder",
                "chi_square_guidance",
            },
            "pin_nerf": {
                "acceleration_config",
                "norm_type",
                "act_type",
                "dropout_p",
                "use_mc_dropout",
                "mc_dropout_p",
                "cold_schedule",
                "config",
                "pos_enc_levels",
                "features",
                "in_channels",
                "out_channels",
                "hidden_dim",
                "num_layers",
                "activation_type",
            },
            "fno": {
                "acceleration_config",
                "norm_type",
                "act_type",
                "dropout_p",
            },
            "graph_unet": {
                "acceleration_config",
                "num_layers",
                "use_mc_dropout",
                "mc_dropout_p",
                "cold_schedule",
                "config",
            },
            "medgs": {
                "acceleration_config",
                "output_type",
                "in_channels",
                "out_channels",
                "embed_dim",
                "input_ch",
                "output_ch",
            },
            "physics_aware_gaussian_splatter": {
                "acceleration_config",
                "output_type",
                "in_channels",
                "out_channels",
                "embed_dim",
                "input_ch",
                "output_ch",
            },
        }

    def map_generator_params(self, model_type: str, **kwargs) -> dict[str, Any]:
        """Map parameters for generator creation.

        Applies model-specific parameter mappings and filters invalid kwargs.
        """
        result = dict(kwargs)

        # Apply model-specific mappings
        if model_type in self._model_specific_mappings:
            mapping = self._model_specific_mappings[model_type]
            for old_key, new_key in mapping.items():
                if old_key in result:
                    result[new_key] = result.pop(old_key)

        for key, value in self._model_default_kwargs.get(model_type, lambda: {})().items():
            result.setdefault(key, value)

        # Filter out model-specific invalid kwargs
        if model_type in self._model_filter_list:
            invalid_keys = self._model_filter_list[model_type]
            result = {k: v for k, v in result.items() if k not in invalid_keys}

        return result

    def map_discriminator_params(self, model_type: str, **kwargs) -> dict[str, Any]:
        """Map parameters for discriminator creation: none is renamed, every name is the constructor's."""
        return dict(kwargs)


class ActivationManager:
    """Component for managing activation functions in models."""

    def __init__(self):
        pass

    def apply_activation(self, model: nn.Module, model_type: str) -> nn.Module:
        """Apply appropriate activation to model output."""
        return model


class ModelValidator:
    """Component for validating model creation parameters."""

    def __init__(self, registry: ModelRegistry):
        self._registry = registry

    def validate_generator_params(self, model_type: str, **kwargs) -> None:
        """Validate generator parameters."""
        pass

    def validate_discriminator_params(self, model_type: str, **kwargs) -> None:
        """Validate discriminator parameters."""
        pass


class ModelCreator:
    """Component for creating model instances with proper parameter handling."""

    def __init__(
        self,
        registry: ModelRegistry,
        parameter_mapper: ParameterMapper,
        validator: ModelValidator,
        activation_manager: ActivationManager,
    ):
        self._registry = registry
        self._parameter_mapper = parameter_mapper
        self._validator = validator
        self._validator = validator
        self._activation_manager = activation_manager
        self._logger = logging.getLogger(__name__)

    @property
    def parameter_mapper(self) -> ParameterMapper:
        """The mapper :meth:`create_generator` renames kwargs with."""
        return self._parameter_mapper

    def bound_generator_class(self, model_type: str) -> type | None:
        """The class bound by the factory over the registry's for ``model_type``, else ``None``."""
        return self._registry.bound_generator_class(model_type)

    def generator_kwargs_route(self, model_type: str) -> tuple[str, type | None]:
        """How :meth:`create_generator` routes ``model_type``'s kwargs, and the class it builds.

        Every model takes the one route, ``"direct"``: the mapper, then the constructor.
        """
        return "direct", self._registry.get_generator_class(model_type)

    def _drop_undeclared_injections(
        self,
        model_type: str,
        generator_class: type,
        mapped: dict[str, Any],
        declared_keys: frozenset[str],
    ) -> dict[str, Any]:
        """``mapped`` without the injected keys the constructor does not take.

        An author-declared key always passes: the judge refused it before the build if the
        constructor does not declare it, so a miss here raises in the constructor.
        """
        from spectramr.models.constructor_schema import (
            Declaration,
            class_constructor_schema,
            read_schema,
        )

        mapper = self._parameter_mapper
        authored = set(mapper.map_generator_params(model_type, **dict.fromkeys(declared_keys)))
        schema = class_constructor_schema(generator_class, model_type)
        takes = (Declaration.NAMED, Declaration.READ)
        return {
            k: v
            for k, v in mapped.items()
            if k in authored or schema.uses_var_kwargs or read_schema(schema, k) in takes
        }

    def create_generator(
        self,
        model_type: str,
        *,
        _declared_keys: frozenset[str] | None = None,
        **kwargs,
    ) -> IGenerator:
        """Create a generator instance from the registry.

        ``_declared_keys`` names the subset of ``kwargs`` the ARM actually wrote
        (``model.model_kwargs``); every other key (``in_channels``, ``out_channels``, the swept
        ``model.*`` fields) is injected only where the constructor takes it. ``None`` (every
        caller that cannot tell the two apart) treats every key as injected. Keyword-only and
        underscore-led so it cannot collide with a YAML-authored model parameter.
        """
        if not self._registry.has_generator(model_type):
            raise ModelCreationError(
                f"Generator type '{model_type}' not registered.{retired_model_hint(model_type)}"
            )

        generator_class = self._registry.get_generator_class(model_type)

        # [FIX] Sanitize input kwargs by converting Pydantic models to dicts
        # This prevents AttributeError: 'Schema' object has no attribute 'get' in older models
        clean_kwargs = {k: dump_declared(v) for k, v in kwargs.items()}

        mapped_params = self._parameter_mapper.map_generator_params(model_type, **clean_kwargs)
        self._validator.validate_generator_params(model_type, **mapped_params)

        mapped_params = self._drop_undeclared_injections(
            model_type, generator_class, mapped_params, _declared_keys or frozenset()
        )

        # [FIX] Coerce list-valued params to scalars ONLY when the constructor
        # actually expects int.  Many generators (U-Nets, etc.) use `features`
        # as a list of channel counts per encoder level.  Blindly taking [0]
        # destroys the architecture and causes downstream "'int' object is not
        # subscriptable / iterable / has no len()" errors.
        _MAYBE_INT_PARAMS = {  # noqa: N806 - in-function constant, pre-existing style
            "in_channels",
            "out_channels",
            "num_layers",
            "num_heads",
            "hidden_dim",
            "latent_dim",
            "embed_dim",
            "embedding_dim",
            "num_coils",
            "num_unrolls",
            "num_cascades",
            "num_stages",
            "features",
        }
        try:
            _sig = inspect.signature(generator_class.__init__)
            _param_annotations = {
                name: p.annotation for name, p in _sig.parameters.items() if name != "self"
            }
        except (ValueError, TypeError):
            _param_annotations = {}

        for k in _MAYBE_INT_PARAMS:
            if k in mapped_params and isinstance(mapped_params[k], (list, tuple)):
                original = mapped_params[k]
                annotation = _param_annotations.get(k, inspect.Parameter.empty)

                # Determine if the constructor wants a scalar
                wants_scalar = False
                if annotation is not inspect.Parameter.empty:
                    ann_str = str(annotation)
                    # Check for int-like annotations
                    if annotation is int or ann_str in ("int", "<class 'int'>"):
                        wants_scalar = True
                    elif (
                        "list" in ann_str.lower()
                        or "tuple" in ann_str.lower()
                        or "sequence" in ann_str.lower()
                    ):
                        wants_scalar = False
                    elif "int" in ann_str and "list" not in ann_str.lower():
                        wants_scalar = True
                else:
                    # No annotation: only coerce single-element lists
                    wants_scalar = len(original) == 1

                if wants_scalar:
                    # F-COERCE-LOUD / 2026-05-20 — silently dropping
                    # ``original[1:]`` is a CLAUDE.md pitfall #9 silent
                    # fallback: a YAML that intended a 5-level UNet
                    # (``features: [32, 64, 128, 256, 512]``) became a
                    # 32-channel residual block while the YAML and
                    # logs both *looked* normal. The 2026-05-19 smoke
                    # surfaced this for ``NeuralODEGenerator`` whose
                    # constructor accepts ``features: int``. Refuse
                    # the silent narrowing if more than one element
                    # would be discarded; let the user pick whether
                    # to flatten or switch generator.
                    if len(original) > 1:
                        raise TypeError(
                            f"[ModelCreator] {generator_class.__name__}.__init__ "
                            f"declares ``{k}: int`` but the YAML passed "
                            f"{original!r}. Silent coercion to {original[0]!r} "
                            f"would discard {len(original) - 1} element(s) and "
                            f"violate CLAUDE.md pitfall #9 (no silent "
                            f"fallback). Either set the YAML key to a single "
                            f"int (e.g. ``{k}: {original[0]}``) or switch "
                            f"to a generator whose constructor accepts a "
                            f"list of channel widths."
                        )
                    mapped_params[k] = original[0]
                    self._logger.warning(
                        f"[ModelCreator] Coerced single-element list param "
                        f"'{k}' {original} → {mapped_params[k]} "
                        f"for {generator_class.__name__} (constructor expects int)"
                    )
                else:
                    self._logger.debug(
                        f"[ModelCreator] Preserving list param '{k}' {original} "
                        f"for {generator_class.__name__} (constructor expects list/sequence)"
                    )

        # A wrapper that forwards to an inner backbone names `_declared_keys` to receive the
        # arm's pre-sweep set; a swept top-level field must not read as an unread knob there.
        from spectramr.core.component_signature import signature_contract

        if "_declared_keys" in signature_contract(generator_class).accepted:
            mapped_params["_declared_keys"] = _declared_keys
        generator = generator_class(**mapped_params)
        generator = self._activation_manager.apply_activation(generator, model_type)
        self._logger.debug(f"ModelCreator created {model_type}: {type(generator)}")
        if generator is None:
            self._logger.error(
                f"CRITICAL: Generator {model_type} became None after creation/activation!"
            )
        return generator

    def create_discriminator(self, model_type: str, **kwargs) -> IDiscriminator:
        """Create a discriminator instance."""
        if not self._registry.has_discriminator(model_type):
            raise ModelCreationError(f"Discriminator type '{model_type}' not registered")

        discriminator_class = self._registry.get_discriminator_class(model_type)
        # [FIX] Sanitize input kwargs by converting Pydantic models to dicts
        clean_kwargs = {k: dump_declared(v) for k, v in kwargs.items()}

        mapped_params = self._parameter_mapper.map_discriminator_params(model_type, **clean_kwargs)
        self._validator.validate_discriminator_params(model_type, **mapped_params)

        mapped_params = declared_constructor_kwargs(
            discriminator_class,
            mapped_params,
            site="spectramr.models.factories.model_factory:create_discriminator",
        )

        # [LOGGING] Trace creation
        self._logger.info(
            f"Creating Discriminator: {model_type} | Class: {discriminator_class.__name__} |Params: {mapped_params}"
        )

        discriminator = discriminator_class(**mapped_params)
        return discriminator

    def inspect_generator_contract(self, model_type: str) -> dict[str, Any]:
        """Inspect the contract/parameters for a generator type."""
        if not self._registry.has_generator(model_type):
            return {}

        generator_class = self._registry.get_generator_class(model_type)
        sig = inspect.signature(generator_class.__init__)
        return {name: param.annotation for name, param in sig.parameters.items() if name != "self"}


class DiscriminatorPairer:
    """Component for creating balanced generator-discriminator pairs."""

    def __init__(self):
        pass

    def pair_discriminator(self, generator_type: str, discriminator_type: str | None = None) -> str:
        """Pair a discriminator with a generator."""
        if discriminator_type:
            return discriminator_type
        # Default pairing logic
        return "patchgan"

    def create_model_pair(
        self, model_type: str, **kwargs
    ) -> tuple[IGenerator, IDiscriminator | None]:
        """Create a generator-discriminator pair with balanced configuration.

        For non-GAN training modes (diffusion, reconstruction, VAE), the discriminator
        is not created to avoid unnecessary memory allocation and computation.
        """
        factory = get_model_factory()

        # Only create discriminator for GAN training
        requires_discriminator = kwargs.pop("requires_discriminator", True)
        generator = factory.create_generator(model_type, **kwargs)
        if not requires_discriminator:
            return generator, None

        # Filter out generator-specific kwargs for discriminator
        disc_kwargs = {k: v for k, v in kwargs.items() if k not in {"in_channels", "out_channels"}}
        discriminator = factory.create_discriminator(
            "patchgan", in_channels=kwargs.get("out_channels", 1), **disc_kwargs
        )
        return generator, discriminator


class CompositeModelFactory:
    """Factory for creating composite models."""

    def create_composite_model(self, config, **kwargs):
        """Create a composite model."""
        raise NotImplementedError("Composite models not yet implemented in consolidated factory")


def get_composite_model_factory():
    """Get the composite model factory instance."""
    return CompositeModelFactory()


class ModelFactory:
    """Concrete factory implementation following SOLID principles for model
    creation.

    This factory provides a centralized way to create generators and
    discriminators while maintaining clean architecture principles. It
    implements the Open/Closed principle by allowing new model types to
    be registered without modifying existing code.

    The factory handles:
    - Generator creation with automatic parameter mapping
    - Discriminator creation with balanced pairing for stable GAN training
    - Model type validation and error handling
    - Singleton pattern for global access

    Attributes:
        _registry (ModelRegistry): Registry component for managing
            available generator and discriminator classes.
        _parameter_mapper (ParameterMapper): Component for mapping
            parameters between different model types.
        _model_creator (ModelCreator): Component for creating
            model instances with proper parameter handling.
        _pairer (DiscriminatorPairer): Component for creating
            balanced generator-discriminator pairs.

    Example:
        >>> factory = ModelFactory()
        >>> gen = factory.create_generator('unet', in_channels=1, out_channels=1)
        >>> disc = factory.create_discriminator('patchgan', in_channels=1)
        >>> gen, disc = factory.create_model_pair('unet',
        ...                                       in_channels=1, out_channels=1)

    Note:
        The factory automatically applies Tanh activation to generators (except
        diffusion models) to ensure outputs are in the [-1, 1] range expected
        by GAN training pipelines.

    """

    _instances: dict[tuple[str, tuple[tuple[str, Any], ...]], "ModelFactory"] = {}
    _warned_unknown: set[tuple[str, str]] = set()
    _DISCRIMINATOR_ONLY_KEYS = {
        "spectral_norm",
        "disc_filters",
        "disc_depth",
        "disc_channels",
        "ndf",
        "num_layers",
    }

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        parameter_mapper: ParameterMapper | None = None,
        activation_manager: ActivationManager | None = None,
        validator: ModelValidator | None = None,
        model_creator: ModelCreator | None = None,
        discriminator_pairer: DiscriminatorPairer | None = None,
    ):
        """Initialize the ModelFactory with SOLID components.

        This constructor uses dependency injection to set up the factory's
        internal components, promoting loose coupling and testability.

        Constructing a factory is **not** deprecated. ``create_generator`` is
        the primitive the canonical builder chain itself calls
        (``GeneratorBuilder.build``), and model-internal composers reach it
        because ``check_layering.sh`` forbids ``models/ -> infrastructure/``.
        """
        # Initialize SOLID components using composition (with DI support)
        # Extract components from parameters or use defaults
        registry = registry or ModelRegistry()
        parameter_mapper = parameter_mapper or ParameterMapper()
        activation_manager = activation_manager or ActivationManager()
        validator = validator or ModelValidator(registry)

        self._registry = registry
        self._parameter_mapper = parameter_mapper
        self._activation_manager = activation_manager
        self._model_creator = model_creator or ModelCreator(
            registry=registry,
            parameter_mapper=parameter_mapper,
            validator=validator,
            activation_manager=activation_manager,
        )
        self._pairer = discriminator_pairer or DiscriminatorPairer()

        # LAZY IMPORT: Avoid circular import with loss_cache
        from spectramr.infrastructure.training.loss_cache import LossModuleCache

        self._loss_cache = LossModuleCache.get_instance()
        self._available_loss_functions = [
            "l1",
            "mse",
            "smooth_l1",
            "bce",
            "bce_with_logits",
            "cross_entropy",
            "huber",
        ]

        self._adapter_ready_models: set[str] = {
            "x_diffusion_latent",
            "x_diffusion",
            "trellis",
        }

        # Initialize logger
        self._logger = logging.getLogger(__name__)

        # Initialize composite model factory lazily
        self._composite_factory = None

        # Register all available models
        self._register_all_models()

    @classmethod
    def create(cls, config: Any, **kwargs: Any) -> Any:
        """Static convenience method to create a model instance from config.

        This allows creating models without manually instantiating the factory
        in simple use cases like inference or standalone scripts.

        Args:
            config: Configuration object or dictionary.
            **kwargs: Extra arguments for model creation. ``model_type``
                overrides ``config.model.model_type``; everything else is
                merged over the fields read off ``config.model``.

        Returns:
            Model instance.

        Raises:
            TypeError: If ``config`` exposes no ``model`` block.
        """
        # ``cls(**kwargs)`` fed the CALLER'S model kwargs into the factory's own
        # dependency-injection constructor, where ``**kwargs: Any`` absorbed them
        # silently, and then passed the same kwargs on to ``create_generator``.
        # The factory takes no model arguments; construct it bare (#1511).
        instance = cls()

        # Extract creation params from config if possible
        creation_kwargs: dict[str, Any] = {}
        model_config = config.model
        if isinstance(model_config, dict):
            creation_kwargs.update(model_config)
        elif hasattr(model_config, "__dict__"):
            creation_kwargs.update(model_config.__dict__)

        # Override with explicit kwargs
        creation_kwargs.update(kwargs)

        # ``model_type`` is a POSITIONAL parameter of ``create_generator`` and is
        # also a field of ``config.model``, so splatting the merged mapping
        # passed it twice: this method raised
        # ``TypeError: create_generator() got multiple values for argument
        # 'model_type'`` on EVERY call, for every model, since it was written --
        # it has no callers, which is the only reason that went unnoticed
        # (#1511, sibling of #1277). Popped rather than dropped so an explicit
        # ``model_type=`` override is honoured instead of silently discarded
        # (non-negotiable 3).
        model_type = creation_kwargs.pop("model_type", None)
        if model_type is None:
            raise TypeError(
                "ModelFactory.create() needs a model type: config.model carries "
                "no 'model_type' and none was passed as a keyword argument."
            )

        return instance.create_generator(model_type, **creation_kwargs)

    def _register_all_models(self) -> None:
        """Bind the one name MODEL_REGISTRY cannot hold.

        Every other name is read live from MODEL_REGISTRY by ``ModelRegistry``. The class
        ``pggs_pipeline`` builds lives in ``application/``, which the model registry walk may not
        import (non-negotiable 5), so this name alone is still bound here.
        """
        try:
            from spectramr.application.pipelines.pggs_pipeline import (
                PGGSReconstructionPipeline,
            )

            self._registry.register_generator("pggs_pipeline", PGGSReconstructionPipeline)
        except ImportError as e:
            self._logger.debug(f"Skipping Pipeline models: {e}")

    def get_available_types(self) -> dict[str, list[str]]:
        """Get list of available generator and discriminator types.

        Returns:
            dict[str, list]: Dictionary with 'generators' and 'discriminators'
                keys containing lists of available model type names.

        Example:
            >>> types = factory.get_available_types()
            >>> print(types['generators'])
            ['unet', 'standard_unet', 'enhanced_unet', ...]

        """
        return {
            "generators": self._registry.get_available_generators(),
            "discriminators": self._registry.get_available_discriminators(),
        }

    def _create_registered_model(
        self,
        kind: str,
        requested_type: str,
        has_registered: Any,
        fetch_class: Any,
        kwargs: dict[str, Any],
    ) -> tuple[str, Any]:
        """Generic helper to create a registered model instance."""
        if not has_registered(requested_type):
            # Try fallback logic if applicable (omitted for now to match basic behavior)
            raise ModelCreationError(
                f"{kind.capitalize()} type '{requested_type}' not registered."
                f"{retired_model_hint(requested_type)}"
            )

        model_class = fetch_class(requested_type)
        # Instantiate directly (assuming kwargs are pre-validated/mapped or passed raw)
        site = f"model_factory:create_{kind}"
        return requested_type, model_class(
            **declared_constructor_kwargs(model_class, kwargs, site=site)
        )

    @property
    def model_creator(self) -> ModelCreator:
        """The creator :meth:`create_generator` delegates to."""
        if self._model_creator is None:
            raise ValueError("Model creator is not initialized")
        return self._model_creator

    def create_generator(self, model_type: str, **kwargs) -> IGenerator:
        """Create a generator instance."""
        if self._model_creator is None:
            raise ValueError("Model creator is not initialized")
        return self._model_creator.create_generator(model_type, **kwargs)

    def create_discriminator(self, model_type: str, **kwargs) -> IDiscriminator:
        """Create a discriminator instance."""
        if self._model_creator is None:
            raise ValueError("Model creator is not initialized")
        return self._model_creator.create_discriminator(model_type, **kwargs)

    def register_generator(
        self,
        name: str,
        generator_class: type[IGenerator],
    ) -> None:
        """Register a new generator type with the factory.

        This method implements the Open/Closed principle by allowing new
        generator types to be added without modifying the factory code.
        It delegates to the ModelRegistry for proper separation of concerns.

        Args:
            name (str): Name to register the generator under.
            generator_class (Type[IGenerator]): Generator class that implements
                the IGenerator interface.

        Raises:
            TypeError: If the generator_class doesn't implement IGenerator.

        Example:
            >>> factory.register_generator('my_generator', MyGeneratorClass)

        """
        self._registry.register_generator(name, generator_class)

    def register_discriminator(
        self,
        name: str,
        discriminator_class: type[IDiscriminator],
    ) -> None:
        """Register a new discriminator type with the factory.

        This method implements the Open/Closed principle by allowing new
        discriminator types to be added without modifying the factory code.
        It delegates to the ModelRegistry for proper separation of concerns.

        Args:
            name (str): Name to register the discriminator under.
            discriminator_class (Type[IDiscriminator]): Discriminator class
                that implements the IDiscriminator interface.

        Raises:
            TypeError: If the discriminator_class doesn't implement
                IDiscriminator.

        Example:
            >>> factory.register_discriminator('my_discriminator',
            ...                                MyDiscriminatorClass)

        """
        self._registry.register_discriminator(name, discriminator_class)

    def inspect_generator_contract(
        self,
        model_type: str,
    ) -> tuple[set[str], bool]:
        if self._model_creator is None:
            raise ValueError("Model creator is not initialized")
        return self._model_creator.inspect_generator_contract(model_type)

    def create_model_pair(
        self,
        model_type: str,
        **kwargs,
    ) -> tuple[IGenerator, IDiscriminator]:
        """Create a generator-discriminator pair with balanced configuration.

        This method creates both a generator and discriminator, automatically
        selecting an appropriate discriminator type based on the generator's
        complexity to ensure stable GAN training. It delegates to the
        DiscriminatorPairer for proper separation of concerns.
        """

        # Delegate to DiscriminatorPairer for balanced pairing, or fallback to
        # simple pairing
        if self._pairer is not None:
            return self._pairer.create_model_pair(model_type, **kwargs)
        # Simple fallback: create generator and default discriminator
        generator = self.create_generator(model_type, **kwargs)
        discriminator = self.create_discriminator(
            "patchgan",
            in_channels=kwargs.get("out_channels", 1),
        )
        return generator, discriminator

    def create_encoder(self, model_type: str, **kwargs) -> IModel:
        """Create an encoder instance of the specified type.

        This method creates encoder models for latent space learning,
        such as VAE encoders and GAN encoders.

        Args:
            model_type (str): Type of encoder to create
                (e.g., 'vae_encoder', 'latent_gan_encoder').
            **kwargs: Model-specific parameters (latent_dim, in_channels,
                etc.).

        Returns:
            IModel: Instantiated encoder implementing the IModel interface.

        Raises:
            ValueError: If the model_type is not registered or invalid.

        Example:
            >>> encoder = factory.create_encoder('vae_encoder',
            ...                                  latent_dim=128)

        """
        _, encoder = self._create_registered_model(
            kind="encoder",
            requested_type=model_type,
            has_registered=self._registry.has_generator,
            fetch_class=self._registry.get_generator_class,
            kwargs=kwargs,
            registered_available_supplier=(self._registry.get_available_generators),
        )
        return cast(IModel, encoder)

    def create_decoder(self, model_type: str, **kwargs) -> IModel:
        """Create a decoder instance of the specified type.

        This method creates decoder models for latent space reconstruction,
        such as VAE decoders.

        Args:
            model_type (str): Type of decoder to create
                (e.g., 'vae_decoder').
            **kwargs: Model-specific parameters (latent_dim, out_channels,
                etc.).

        Returns:
            IModel: Instantiated decoder implementing the IModel interface.

        Raises:
            ValueError: If the model_type is not registered or invalid.

        Example:
            >>> decoder = factory.create_decoder('vae_decoder',
            ...                                  latent_dim=128)

        """
        _, decoder = self._create_registered_model(
            kind="decoder",
            requested_type=model_type,
            has_registered=self._registry.has_generator,
            fetch_class=self._registry.get_generator_class,
            kwargs=kwargs,
            registered_available_supplier=(self._registry.get_available_generators),
        )
        return cast(IModel, decoder)

    def create_diffusion_model(
        self,
        model_type: str,
        in_channels: int = 1,
        out_channels: int = 1,
        *,
        device: str,
        **kwargs,
    ) -> tuple[Any, Any]:
        """Create a diffusion model with its corresponding process.

        This method creates a diffusion model by combining a generator backbone
        with a diffusion process (noise scheduler).

        Args:
            model_type: Type of diffusion model to create
                (e.g., 'standard_unet_diffusion', 'vit_kan_cold').
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            device: Device to place the model on.
            **kwargs: Additional parameters for generator and diffusion process.

        Returns:
            tuple: (diffusion_process, model) where diffusion_process is the
                noise scheduler and model is the generator backbone.

        """
        return self._create_diffusion_model_internal(
            model_type, in_channels, out_channels, device=device, **kwargs
        )

    def create_time_conditioned_generator(
        self,
        model_type: str,
        time_embed_type: str = "sinusoidal",
        **kwargs,
    ) -> IGenerator:
        """Create a generator with time conditioning."""
        kwargs["time_embedding_type"] = time_embed_type
        return self.create_generator(model_type, **kwargs)

    def _create_diffusion_model_internal(
        self,
        model_type: str,
        in_channels: int = 1,
        out_channels: int = 1,
        *,
        device: str,
        **kwargs,
    ) -> tuple[Any, Any]:
        """Internal method to create diffusion models."""
        # Handle backward compatibility: map in_channels to in_channels
        if "in_channels" in kwargs and "in_channels" not in locals():
            in_channels = kwargs.pop("in_channels")

        # An accelerator request that cannot be met raises; CPU only when the caller asks for it.
        if torch.device(device).type != "cpu":
            device = resolve_torch_device(
                device, pipeline="train", source="ModelFactory(device=)"
            ).device

        # --- 1. Get Model Configuration ---
        lookup_key = model_type.lower()
        config = DIFFUSION_CONFIGS.get(lookup_key)

        if not config:
            available_types = ", ".join(sorted(DIFFUSION_CONFIGS.keys()))
            raise ValueError(
                f"Unknown model_type: {model_type}. Available types: {available_types}",
            )

        # --- 2. Instantiate Model using Model Factory ---
        generator_type = config["generator_type"]
        generator_params = {**config.get("generator_params", {}), **kwargs}

        # Filter out diffusion-specific parameters that don't belong to generators
        diffusion_specific_params = {
            "time_dim",
            "gradient_clip_val",
            "enable_gradient_checkpointing",
            "gradient_lambda",
            "entropy_lambda",
            "ssim_lambda",
            "min_dof",
            "max_dof",
            "dof_schedule",
            "gaussian_approximation_threshold",
            "v_min",
            "v_max",
            "degradation_type",
            "cold_schedule",
            "restoration_steps",
        }

        # Remove diffusion-specific parameters from generator params
        filtered_generator_params = {
            k: v for k, v in generator_params.items() if k not in diffusion_specific_params
        }

        # Create generator using the model factory
        try:
            model = self.create_generator(
                generator_type,
                in_channels=in_channels,
                out_channels=out_channels,
                **filtered_generator_params,
            )
            # Set device and time embedding flag if supported
            try:
                model = model.to(device)
            except AttributeError as _exc:
                logger.debug("Suppressed exception: %s", _exc)  # Model doesn't support .to() method

            try:
                model.has_time_embedding = True  # Flag for the trainer
            except (AttributeError, TypeError) as _exc:
                logger.debug(
                    "Suppressed exception: %s", _exc
                )  # Model doesn't support has_time_embedding attribute
        except Exception as e:
            self._logger.error(f"Failed to create generator {generator_type}: {e}")
            raise ValueError(
                f"Failed to create generator '{generator_type}' with "
                f"parameters: in_channels={in_channels}, out_channels={out_channels}, "
                f"additional_params={generator_params}",
            ) from e

        # --- 2b. Ensure Time Conditioning Support ---
        # If the model is intended for diffusion but doesn't accept 'timesteps' or 't',
        # wrap it in TimeConditionedWrapper.
        supports_time = False
        if hasattr(model, "forward"):
            sig = inspect.signature(model.forward)
            # Check for common time argument names
            if any(p in sig.parameters for p in ["t", "timestep", "timesteps"]):
                supports_time = True

        if not supports_time:
            self._logger.info(
                f"Model {generator_type} does not accept timesteps in forward(). "
                "Wrapping in TimeConditionedWrapper for diffusion training."
            )
            # Extract time embedding parameters
            time_dim = int(kwargs.get("time_dim", 256))
            max_timesteps = int(kwargs.get("num_timesteps", DEFAULT_DIFFUSION_TIMESTEPS))

            model = TimeConditionedWrapper(
                model, time_embed_dim=time_dim, max_timesteps=max_timesteps
            )

        # --- 3. Instantiate Diffusion Process ---
        diffusion_class = DIFFUSION_PROCESSES[config["diffusion_class"]]["class"]
        # Combine parameters from config and function call
        diffusion_params = {
            **DIFFUSION_PROCESSES[config["diffusion_class"]].get("diffusion_params", {}),
            **kwargs,
        }

        # Handle tuple-based kwarg mapping from the config
        # for backward compatibility
        for key, value in list(diffusion_params.items()):
            if isinstance(value, tuple) and len(value) == 2:
                kwarg_name, default_value = value
                diffusion_params[key] = kwargs.get(kwarg_name, default_value)

        # Filter parameters for the diffusion process constructor
        diffusion_sig = inspect.signature(diffusion_class.__init__)
        valid_diffusion_keys = {p.name for p in diffusion_sig.parameters.values()}
        filtered_diffusion_params = {
            k: v for k, v in diffusion_params.items() if k in valid_diffusion_keys
        }
        filtered_diffusion_params["device"] = device

        diffusion_process = diffusion_class(**filtered_diffusion_params)

        # Set noise type if specified in config
        if "noise_type" in config:
            diffusion_process.noise_type = config["noise_type"]

        return diffusion_process, model

    def get_available_diffusion_types(self) -> list[str]:
        """Get list of available diffusion model types.

        Returns:
            list: list of available diffusion model type strings

        """
        return sorted(DIFFUSION_CONFIGS.keys())

    def create_guidance_free_classifier(
        self,
        num_classes: int = 2,
        input_channels: int = 1,
        image_size: int = 256,
        backbone_type: str = "cnn",
        device: str | None = None,
    ) -> Any:
        """Create a guidance-free classifier for diffusion models.

        Args:
            num_classes: Number of classes to classify
            input_channels: Number of input channels
            image_size: Input image size (assumed square)
            backbone_type: Type of backbone network
            device: Device to run on

        Returns:
            GuidanceFreeClassifier instance

        """
        from spectramr.infrastructure.di.di_container import resolve_service
        from spectramr.models.classifiers.guidance_free_classifier import (
            GuidanceFreeClassifier,
        )

        classifier = GuidanceFreeClassifier(
            num_classes=num_classes,
            input_channels=input_channels,
            image_size=image_size,
            backbone_type=backbone_type,
            device=device,
        )

        # Lazy logger resolution to avoid import-time DI issues
        from spectramr.infrastructure.services import ILoggingService

        logger = resolve_service(ILoggingService)
        logger.log_info(
            f"Created {classifier.name} with {classifier.get_parameter_count():,} parameters",
        )

        return classifier

    def get_available_classifier_types(self) -> list[str]:
        """Get list of available classifier types.

        Returns:
            list of available classifier type strings

        """
        return ["guidance_free_cnn"]

    def create_classifier_from_config(self, config: dict[str, Any]) -> Any:
        """Create a classifier from configuration dictionary.

        Args:
            config: Configuration dictionary containing classifier parameters

        Returns:
            Configured classifier instance

        """
        return self.create_guidance_free_classifier(
            num_classes=config.get("num_classes", 2),
            input_channels=config.get("input_channels", 1),
            image_size=config.get("image_size", 256),
            backbone_type=config.get("backbone_type", "cnn"),
            device=config.get("device"),
        )


# The shared factory; a DI-injected component bypasses it.
_shared_factory: ModelFactory | None = None


def get_model_factory(
    # DI Injection points
    registry: Optional["ModelRegistry"] = None,
    parameter_mapper: Optional["ParameterMapper"] = None,
    validator: Optional["ModelValidator"] = None,
) -> ModelFactory:
    """Return the shared model factory, or a fresh one when a DI component is injected.

    The unknown-model policy (#1338) and the unread ``strict_kwargs`` /
    ``strict_model_kwargs`` knob (kwargs step 2b) are gone: every creation path raises
    ``ModelCreationError`` on an unregistered name, and the judge refuses an undeclared key.
    """
    global _shared_factory
    if registry is not None or parameter_mapper is not None or validator is not None:
        return ModelFactory(
            registry=registry, parameter_mapper=parameter_mapper, validator=validator
        )
    if _shared_factory is None:
        _shared_factory = ModelFactory()
    return _shared_factory


from spectramr.shared.utils.metaclass import ModuleABCMeta


class TimeConditionedWrapper(nn.Module, IGenerator, metaclass=ModuleABCMeta):
    """Wrapper that adds time conditioning to any generator model.

    This class wraps a base generator and adds time conditioning capabilities,
    enabling it to be used as a denoising model in diffusion processes.
    """

    def __init__(
        self,
        model: nn.Module,
        time_embed_dim: int = 128,
        max_timesteps: int = DEFAULT_DIFFUSION_TIMESTEPS,
        time_embed_type: str = "sinusoidal",
    ):
        """Initialize the time-conditioned wrapper.

        Args:
            model: Base generator model to wrap
            time_embed_dim: Dimension of time embeddings
            max_timesteps: Maximum number of timesteps
            time_embed_type: Type of time embedding

        """
        super().__init__()
        self.model = model
        self.time_embed_dim = time_embed_dim
        self.max_timesteps = max_timesteps
        self.time_embed_type = time_embed_type

        self.time_embedding = self._create_time_embedding(
            time_embed_type, time_embed_dim, max_timesteps
        )

    def _create_time_embedding(self, embed_type: str, dim: int, max_timesteps: int) -> nn.Module:
        """Create time embedding module using a registry-based approach."""
        factories = {
            "sinusoidal": self._create_sinusoidal,
            "simple": self._create_simple,
            "kan": self._create_kan,
            "simple_kan": self._create_simple_kan,
        }

        factory = factories.get(embed_type)
        if factory is None:
            raise ValueError(f"Unknown time embedding type: {embed_type}")

        return factory(dim, max_timesteps)

    def _create_sinusoidal(self, dim: int, max_timesteps: int) -> nn.Module:
        from ..diffusion.simple_enhanced_diffusion import SimpleTimeEmbedding

        return SimpleTimeEmbedding(dim)

    def _create_simple(self, dim: int, max_timesteps: int) -> nn.Module:
        return nn.Embedding(max_timesteps, dim)

    def _create_kan(self, dim: int, max_timesteps: int) -> nn.Module:
        from ..blocks.embeddings import KANTimeEmbedding

        return KANTimeEmbedding(dim, max_timesteps=max_timesteps)

    def _create_simple_kan(self, dim: int, max_timesteps: int) -> nn.Module:
        from ..diffusion.simple_enhanced_diffusion import SimpleKANTimeEmbedding

        return SimpleKANTimeEmbedding(dim, max_timesteps)

    @property
    def name(self) -> str:
        """Returns the model name."""
        model_name = self.model.name
        return f"TimeConditioned{model_name}"

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with optional time conditioning.

        Args:
            x: Input tensor
            t: Time step tensor (optional)

        Returns:
            Output tensor
        """
        if t is not None:
            # Ensure t is on the correct device
            device = (
                next(self.model.parameters()).device
                if hasattr(self.model, "parameters")
                else x.device
            )
            t = t.to(device)

            # Get time embeddings
            time_emb = self.time_embedding(t)
            # For simplicity, add time embedding as a bias to the output
            # In a full implementation, this would be injected into the model
            output = self.model(x)

            # Broadcast time embedding to match output shape
            # output shape: (batch, channels, spatial_dim1, spatial_dim2, ...)
            batch_size = output.shape[0]
            spatial_dims = output.ndim - 2

            # Reshape time_emb to (batch, time_dim, 1, 1, ...)
            view_shape = (batch_size, -1) + (1,) * spatial_dims
            time_emb_reshaped = time_emb.view(view_shape)

            # Expand to match output spatial dimensions
            # (batch, time_dim, spatial_dim1, spatial_dim2, ...)
            expand_shape = (batch_size, -1) + output.shape[2:]
            time_emb_expanded = time_emb_reshaped.expand(expand_shape)

            # Slice to match output channels
            if time_emb_expanded.shape[1] >= output.shape[1]:
                return output + time_emb_expanded[:, : output.shape[1]]
            else:
                # If time embedding is smaller, repeat it
                repeats = (output.shape[1] // time_emb_expanded.shape[1]) + 1
                time_emb_repeated = time_emb_expanded.repeat(1, repeats, *([1] * spatial_dims))
                return output + time_emb_repeated[:, : output.shape[1]]

        return self.model(x)

    def generate(self, z: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate samples from latent space."""
        return self.forward(z, **kwargs)

    def get_output_shape(
        self,
        input_shape: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Returns the output shape for a given input shape."""
        # Try to infer from the model if it has this method
        if hasattr(self.model, "get_output_shape"):
            return self.model.get_output_shape(input_shape)
        # Otherwise, assume same shape
        return input_shape

    def get_parameter_count(self) -> int:
        """Returns the total number of parameters in the model."""
        return sum(p.numel() for p in self.parameters())


def list_available_models() -> dict[str, list[str]]:
    """Get lists of all available generator and discriminator types.

    Returns:
        dict[str, list]: Dictionary with 'generators' and 'discriminators'
            keys containing lists of available model type names.

    """
    factory = get_model_factory()
    return factory.get_available_types()


def create_model_pair(
    model_type: str,
    in_channels: int = 1,
    out_channels: int = 1,
    **kwargs: Any,
) -> tuple[torch.nn.Module | None, torch.nn.Module | None]:
    """Create a generator-discriminator pair for the given model type.

    This is a module-level convenience function that uses the default model factory.

    Args:
        model_type: Type of model to create
        in_channels: Number of input channels
        out_channels: Number of output channels
        **kwargs: Additional arguments for model creation

    Returns:
        Tuple of (generator, discriminator) models
    """
    factory = get_model_factory()
    return factory.create_model_pair(
        model_type, in_channels=in_channels, out_channels=out_channels, **kwargs
    )
