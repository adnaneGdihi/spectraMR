"""Capability queries over the model registry (boolean flags, native spatial rank)."""

from typing import Any

from spectramr.models.capabilities import ModelCapabilities
from spectramr.models.registry import MODEL_REGISTRY, get_model_capabilities


def _boolean_capability_fields() -> frozenset[str]:
    """The ``ModelCapabilities`` fields that are boolean flags.

    Keyed on the annotation rather than on ``__dataclass_fields__`` wholesale,
    because a truthiness read of a non-boolean field answers a question nobody
    asked: ``spatial_dims=(2, 3)`` would make
    ``model_supports(name, "spatial_dims")`` return True, which is neither
    wrong-and-loud nor right.
    """
    return frozenset(
        fname
        for fname, f in ModelCapabilities.__dataclass_fields__.items()
        if "bool" in str(f.type)
    )


def model_supports(name: str, capability: str) -> bool:
    """Return True if the registered model declares the given boolean capability.

    Reads the nested :class:`ModelCapabilities` -- the single owner of every
    capability flag since #1916.

    Raises on an unknown *capability*, and this replaces a documented silent
    fallback. The old implementation was ``entry.get(capability, False)``
    against a dict whose only keys were ``class``/``mode``/``capabilities``
    plus two ad-hoc flags, so every nested flag name answered False without
    erroring -- ``model_supports(m, "accepts_complex")`` was False for all 586
    models while 18 genuinely declared it. A typo'd flag name was
    indistinguishable from a model that does not have the capability, and both
    read as a confident "no" (non-negotiable 3).

    Returns False for an unknown *model*, which is deliberate and is not the
    same fallback. A model name arriving here has already passed the registry
    lookup that raises on an unknown name; the audit layer owns the loud
    failure for a bad ``model_type``, and answering False keeps this helper
    usable for "is this optional component present and capable?" probes.

    Args:
        name: Registered model name.
        capability: A boolean field of :class:`ModelCapabilities`.

    Raises:
        ValueError: If ``capability`` is not a boolean capability field.
    """
    valid = _boolean_capability_fields()
    if capability not in valid:
        raise ValueError(
            f"Unknown model capability {capability!r}. "
            f"Valid boolean capabilities: {sorted(valid)}. "
            f"Capability flags live on ModelCapabilities "
            f"(spectramr/models/capabilities.py); declare new ones there and "
            f"pass them through register_model()."
        )
    caps = get_model_capabilities(name)
    if caps is None:
        return False
    return getattr(caps, capability) is True


def resolve_model_spatial_dims(model_block: Any) -> int:
    """Return the spatial rank a model runs at, reconciling the registry with the YAML.

    The registry's ``spatial_dims`` declaration is the one owner of a model's native
    rank. An unannotated model falls back to ``model.spatial_dims``. An explicit
    YAML value that contradicts the declared rank raises, and so does a declared
    rank set that does not contain the YAML value.

    Args:
        model_block: The ``model`` block (``ModelConfigSchema``); its
            ``model_fields_set`` tells an explicit ``spatial_dims`` from the default.
    """
    declared = int(model_block.spatial_dims)
    # A duck-typed stand-in (the audit probe) carries no schema defaults, so its value is declared.
    fields_set = getattr(model_block, "model_fields_set", None)
    explicit = True if fields_set is None else "spatial_dims" in fields_set
    caps = get_model_capabilities(model_block.model_type)
    native = None if caps is None else caps.spatial_dims
    if native is None:
        return declared
    if len(native) == 1:
        if explicit and declared != native[0]:
            raise ValueError(
                f"model.spatial_dims={declared} contradicts model_type "
                f"{model_block.model_type!r}, which declares spatial_dims={native[0]}. "
                f"Set model.spatial_dims={native[0]} or remove the explicit key."
            )
        return native[0]
    if declared not in native:
        raise ValueError(
            f"model.spatial_dims={declared} is not one of model_type "
            f"{model_block.model_type!r}'s declared ranks {native}."
        )
    return declared


def list_models_with_capability(capability: str) -> list[str]:
    """Return all registered model names that declare ``capability=True``.

    Reads the nested :class:`ModelCapabilities` through
    :func:`model_supports`, so this list and that predicate cannot disagree.
    Before #1916 they agreed only by accident: both read the ad-hoc top-level
    keys, so both were blind to the same nested flags, and this function fed
    the audit's "compatible models" fix hint -- which rendered
    ``<no models declare this capability>`` for a capability 18 models declare.

    Raises ValueError on an unknown capability, via :func:`model_supports`.
    """
    return [n for n in MODEL_REGISTRY if model_supports(n, capability)]
