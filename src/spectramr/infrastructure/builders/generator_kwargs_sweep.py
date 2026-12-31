"""Second half of generator-kwargs resolution: the top-level ``model.*`` field sweep.

Owned by ``GeneratorBuilder.build``; ``generator_kwargs.resolve_generator_kwargs`` is the
first half (see that module's docstring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr.infrastructure.builders.generator_contract import (
    SKIP_MODEL_FIELDS as _SKIP_MODEL_FIELDS,
)
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims


@dataclass(frozen=True)
class ResolvedGeneratorKwargs:
    """The kwargs a generator is constructed with, plus what the arm declared.

    Attributes:
        kwargs: Constructor keyword arguments, excluding ``in_channels`` and
            ``out_channels`` (``GeneratorBuilder`` passes those explicitly).
        declared_keys: Keys present before the opportunistic sweep. ``construct_generator``
            needs the two apart: a top-level field forwarded on spec and
            swallowed by a ``**kwargs`` constructor is expected, while a
            ``model_kwargs`` entry that lands nowhere is the ``sobolev_order``
            failure (#560, #878).
    """

    kwargs: dict[str, Any]
    declared_keys: frozenset[str]


def apply_model_field_sweep(kwargs: dict[str, Any], config: Any) -> ResolvedGeneratorKwargs:
    """Strip the explicit channel args, snapshot, then sweep top-level fields.

    The second half of resolution, owned by ``GeneratorBuilder.build``.

    Args:
        kwargs: Kwargs so far -- from :func:`resolve_generator_kwargs` on the
            training path, or a caller's own ``with_parameter`` values.
        config: Provides ``config.model`` for the sweep. A Pydantic schema is
            swept over its declared ``model_fields`` (so an unset field still
            contributes its default); anything else is swept over its instance
            ``__dict__``. Both honour ``_SKIP_MODEL_FIELDS``, so a duck-typed
            stand-in forwards ``spatial_dims`` and withholds ``input_type`` /
            ``output_type`` exactly as a real config does.

    Returns:
        The swept kwargs and the pre-sweep ``declared_keys`` snapshot.
    """
    kwargs = dict(kwargs)

    # 4. The builder passes these explicitly; leaving them here raises
    #    "multiple values for keyword argument".
    kwargs.pop("in_channels", None)
    kwargs.pop("out_channels", None)

    # 5. Snapshot BEFORE the opportunistic sweep below adds to it.
    declared_keys = frozenset(kwargs)

    # 6. Forward top-level config.model.* fields the constructor might accept
    #    (spatial_dims, base_channels, depth, ...). Without this,
    #    `model.spatial_dims: 3` was dropped before reaching MONAI, defaulting
    #    the model to Conv2d and crashing on 3D data (#560, #878). ``construct_generator``
    #    injects only those the constructor takes, so unknown fields drop harmlessly.
    model_cfg = getattr(config, "model", None)
    if model_cfg is None:
        return ResolvedGeneratorKwargs(kwargs=kwargs, declared_keys=declared_keys)
    # Declared fields for a schema; instance attributes for anything else. The
    # probe passes duck-typed stand-ins, and forwarding must not depend on
    # which kind it got -- that difference is the divergence this module exists
    # to remove.
    field_names = getattr(type(model_cfg), "model_fields", None) or vars(model_cfg)
    if field_names:
        for field_name in field_names:
            if field_name in _SKIP_MODEL_FIELDS or field_name in kwargs:
                continue
            value = getattr(model_cfg, field_name, None)
            if field_name == "spatial_dims" and value is not None:
                # The rank the flatten gate and the builder both use, not the raw YAML default.
                value = resolve_model_spatial_dims(model_cfg)
            if value is None:
                continue
            kwargs.setdefault(field_name, value)

    return ResolvedGeneratorKwargs(kwargs=kwargs, declared_keys=declared_keys)
