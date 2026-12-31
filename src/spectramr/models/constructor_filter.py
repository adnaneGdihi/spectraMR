"""Keep only the keys a constructor declares, for call sites that build a class unfiltered.

``construct_generator`` filters ``model_kwargs`` against the signature; a handful of other
sites (strategies, wrappers that build an inner model, the leaf builders, the probes) call
``cls(**kwargs)`` directly. Those pass a bag larger than the class declares, which works
only while the class swallows it in ``**kwargs``. :func:`declared_constructor_kwargs` is the
one place that drops the undeclared keys, so removing an unused ``**kwargs`` from a class
cannot turn one into a ``TypeError``. The class-level facts come from
:func:`~spectramr.models.constructor_schema.class_constructor_schema`.

A class whose ``**kwargs`` is read or forwarded is passed through whole: filtering it would
change what it builds. A class with no owned ``__init__`` declares no contract and is also
passed through.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from typing import Any

from spectramr.models.constructor_schema import ConstructorSchema, class_constructor_schema

__all__ = ["cached_constructor_schema", "declared_constructor_kwargs"]

logger = logging.getLogger(__name__)


@functools.cache
def cached_constructor_schema(cls: type) -> ConstructorSchema:
    """``class_constructor_schema`` for a registered class, read from its source once."""
    return class_constructor_schema(cls)


def declared_constructor_kwargs(
    cls: type, kwargs: Mapping[str, Any], *, site: str
) -> dict[str, Any]:
    """``kwargs`` restricted to what ``cls.__init__`` names; the drop is logged at ``site``."""
    schema = cached_constructor_schema(cls)
    if not schema.owner or schema.uses_var_kwargs:
        return dict(kwargs)
    kept = {k: v for k, v in kwargs.items() if schema.declares(k)}
    dropped = sorted(set(kwargs) - set(kept))
    if dropped:
        logger.warning(
            "%s: %s does not declare %s; dropped before construction.",
            site,
            cls.__name__,
            ", ".join(dropped),
        )
    return kept
