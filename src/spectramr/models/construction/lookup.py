"""The class a registered name builds, split by its declared role, read live from the registry."""

from __future__ import annotations

from typing import Any

__all__ = ["discriminator_class", "generator_class", "generator_classes"]


def _registry() -> dict[str, dict[str, Any]]:
    import spectramr.models.registry as registry
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()
    return registry.MODEL_REGISTRY


def _is_discriminator(meta: dict[str, Any]) -> bool:
    return meta.get("role") == "discriminator"


def _class(name: str, *, discriminator: bool) -> type | None:
    meta = _registry().get(name)
    if meta is None or _is_discriminator(meta) != discriminator:
        return None
    return meta.get("class")


def generator_classes() -> dict[str, type]:
    """Every registered generator name and its class."""
    return {
        name: meta["class"]
        for name, meta in _registry().items()
        if meta.get("class") is not None and not _is_discriminator(meta)
    }


def generator_class(name: str) -> type | None:
    """The class of generator ``name``; ``None`` when no generator has that name."""
    return _class(name, discriminator=False)


def discriminator_class(name: str) -> type | None:
    """The class of discriminator ``name``; ``None`` when no discriminator has that name."""
    return _class(name, discriminator=True)
