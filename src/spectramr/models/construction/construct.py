"""Build a registered model from its name and arguments.

The leaf builders the directors drive call these for a top-level model, and ``build_child``
calls them for a model inside another one. They sit in ``models/`` because a model may not
import the builders.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from spectramr.models.construction.declared_dump import dump_declared
from spectramr.models.construction.generator_params import map_generator_params
from spectramr.models.construction.lookup import discriminator_class, generator_class
from spectramr.models.constructor_filter import (
    cached_constructor_schema,
    declared_constructor_kwargs,
)
from spectramr.models.constructor_schema import ConstructorSchema, Declaration, read_schema
from spectramr.models.errors import ModelCreationError
from spectramr.models.former_names import retired_model_hint
from spectramr.models.interfaces import IDiscriminator, IGenerator

__all__ = ["construct_discriminator", "construct_generator"]

logger = logging.getLogger(__name__)

#: Parameters an arm may write as a one-element list for a constructor that takes an int.
_MAYBE_INT_PARAMS = (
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
)


def _drop_undeclared_injections(
    model_type: str,
    schema: ConstructorSchema,
    mapped: dict[str, Any],
    declared_keys: frozenset[str],
) -> dict[str, Any]:
    """``mapped`` without the injected keys the constructor does not take.

    An author-declared key always passes: the judge refused it before the build if the
    constructor does not declare it, so a miss here raises in the constructor.
    """
    authored = set(map_generator_params(model_type, dict.fromkeys(declared_keys)))
    takes = (Declaration.NAMED, Declaration.READ)
    return {
        k: v
        for k, v in mapped.items()
        if k in authored or schema.uses_var_kwargs or read_schema(schema, k) in takes
    }


def _wants_scalar(annotation: Any, value: list[Any] | tuple[Any, ...]) -> bool:
    if annotation is inspect.Parameter.empty:
        return len(value) == 1
    text = str(annotation).lower()
    return "int" in text and not any(kind in text for kind in ("list", "tuple", "sequence"))


def _narrow_single_element_lists(cls: type, params: dict[str, Any]) -> dict[str, Any]:
    """``[64]`` as ``64`` where the constructor takes an int; a longer list there raises.

    Many generators take ``features`` as one width per level, so a list is narrowed only on
    the constructor's own annotation, and never by dropping elements.
    """
    try:
        signature = inspect.signature(cls.__init__).parameters
    except (ValueError, TypeError):
        signature = {}
    narrowed = dict(params)
    for key in _MAYBE_INT_PARAMS:
        value = params.get(key)
        if not isinstance(value, (list, tuple)):
            continue
        annotation = signature[key].annotation if key in signature else inspect.Parameter.empty
        if not _wants_scalar(annotation, value):
            continue
        if len(value) > 1:
            raise TypeError(
                f"{cls.__name__}.__init__ declares ``{key}: int`` but the YAML passed {value!r}. "
                f"Using {value[0]!r} would discard {len(value) - 1} element(s). Set a single int "
                f"(e.g. ``{key}: {value[0]}``), or a generator that takes a list of widths."
            )
        narrowed[key] = value[0]
        logger.warning("%s takes an int %r: %r read as %r", cls.__name__, key, value, value[0])
    return narrowed


def construct_generator(
    model_type: str, *, _declared_keys: frozenset[str] | None = None, **kwargs: Any
) -> IGenerator:
    """Build the generator registered as ``model_type``.

    ``_declared_keys`` names the subset of ``kwargs`` the arm wrote (``model.model_kwargs``);
    every other key is injected only where the constructor takes it. ``None`` treats every key
    as injected. Underscore-led so it cannot collide with a YAML-authored model parameter.

    Raises:
        ModelCreationError: When no generator is registered as ``model_type``.
        TypeError: When a list of several values is given for an int parameter.
    """
    cls = generator_class(model_type)
    if cls is None:
        raise ModelCreationError(
            f"Generator type '{model_type}' not registered.{retired_model_hint(model_type)}"
        )
    schema = cached_constructor_schema(cls)
    params = map_generator_params(model_type, {k: dump_declared(v) for k, v in kwargs.items()})
    params = _drop_undeclared_injections(model_type, schema, params, _declared_keys or frozenset())
    params = _narrow_single_element_lists(cls, params)
    # A wrapper that forwards to an inner backbone names `_declared_keys` to receive the
    # arm's pre-sweep set; a swept top-level field must not read as an unread knob there.
    if schema.declares("_declared_keys"):
        params["_declared_keys"] = _declared_keys
    return cls(**params)


def construct_discriminator(model_type: str, **kwargs: Any) -> IDiscriminator:
    """Build the discriminator registered as ``model_type``.

    Raises:
        ModelCreationError: When no discriminator is registered as ``model_type``.
    """
    cls = discriminator_class(model_type)
    if cls is None:
        raise ModelCreationError(f"Discriminator type '{model_type}' not registered")
    params = declared_constructor_kwargs(
        cls, {k: dump_declared(v) for k, v in kwargs.items()}, site="construct_discriminator"
    )
    logger.info("Creating discriminator %s (%s) with %s", model_type, cls.__name__, params)
    return cls(**params)
