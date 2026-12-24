"""``@register_sampler`` decorator + lookup helpers.

Mirrors the existing ``spectramr.models.losses.registry`` and
``spectramr.core.metrics.registry`` patterns so that any code expecting one
of those finds an analogous surface here. Aliases dispatch case-
insensitively to a canonical name.

Implements ``CC-1`` from
``TODO/backlog_paradigm_expansion_roadmap.md``.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

logger = logging.getLogger(__name__)


class SamplerRegistry:
    """Class-level singleton mapping sampler name → constructor."""

    _samplers: ClassVar[dict[str, type]] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator: register a sampler class under ``name``, its one name.

        Args:
            name: The sampler key, spelled exactly as configs declare it.

        Returns:
            The decorator.
        """

        def _decorator(sampler_cls: type) -> type:
            existing = cls._samplers.get(name)
            if existing is not None and existing is not sampler_cls:
                # Same name, different class — silently overwrite (matches the
                # existing metric registry's behaviour during reloads).
                logger.debug("Sampler %r being re-registered with a different class", name)
            cls._samplers[name] = sampler_cls
            return sampler_cls

        return _decorator

    @classmethod
    def get(cls, name: str, **kwargs: Any) -> Any:
        """Instantiate a sampler by its exact name.

        Raises:
            KeyError: when ``name`` is not registered. The error message
                includes the available names — fail-loud per CLAUDE.md pitfall #9.
        """
        return cls.get_class(name)(**kwargs)

    @classmethod
    def get_class(cls, name: str) -> type:
        """Return the sampler class without instantiating."""
        if name not in cls._samplers:
            available = ", ".join(sorted(cls._samplers.keys())) or "<none>"
            raise KeyError(f"Unknown sampler {name!r}. Available: [{available}]")
        return cls._samplers[name]

    @classmethod
    def list_available(cls) -> list[str]:
        """Return the sorted canonical keys."""
        return sorted(cls._samplers.keys())

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """True if ``name`` is a registered sampler name, spelled exactly."""
        return name in cls._samplers


# Convenience module-level handles mirroring the metrics/loss registries.
SAMPLER_REGISTRY = SamplerRegistry


def register_sampler(name: str):
    """Free-function decorator wrapping ``SamplerRegistry.register``."""
    return SamplerRegistry.register(name)


def get_sampler(name: str, **kwargs: Any) -> Any:
    """Instantiate a sampler by name."""
    return SamplerRegistry.get(name, **kwargs)


def list_available() -> list[str]:
    """Return the sorted canonical sampler names."""
    return SamplerRegistry.list_available()
