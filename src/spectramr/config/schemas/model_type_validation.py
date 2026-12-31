"""The ``model.model_type`` registry check, split from :mod:`spectramr.config.schemas.model`.

One function serves both callers: ``TrainingSettings._finalize_from_dict`` (before schema
construction, with the config's source in the message) and the ``ModelConfigSchema`` field
validator.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def validate_model_type(value: str, *, source: str | None = None) -> str:
    """Accept ``value`` if the model registry holds it after a full population; raise otherwise.

    **Fast path.** A name in the generated manifest (:mod:`spectramr.models.name_manifest`) is
    accepted without importing any model module. The manifest equals the in-tree registry key
    set -- a unit test fails when it does not -- so the answer is the one a full population would
    give, without the ~7 s of imports. The registry is populated later by whoever reads it
    (``construct_generator``, the audit, ``build_container``).

    **Slow path** (the name is not in the manifest, or a plugin could import before the in-tree
    walk): populate and check ``MODEL_REGISTRY``. The walk must precede such a plugin so that a
    collision with an in-tree name raises. An installed ``spectramr.models`` entry point does not
    need this: only ``populate_model_registry`` loads it, always after the walk.

    The registry is the only authority (#978); the static ``VALID_MODEL_TYPES`` whitelist is
    the advertised-surface contract and is deliberately not consulted.
    """
    from spectramr.models.name_manifest import REGENERATE_COMMAND, manifest_names
    from spectramr.plugins import plugins_may_import_before_models

    early_plugins = plugins_may_import_before_models()
    if not early_plugins and value in manifest_names():
        return value

    from spectramr.models.init_registry import get_registry_import_failures, populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    # Not gated on emptiness: eager ``@register_model`` side effects leave the registry
    # PARTIALLY populated, so an emptiness check would skip the walk and every alias.
    populate_model_registry()
    if value in MODEL_REGISTRY:
        module = getattr(MODEL_REGISTRY[value].get("class"), "__module__", "")
        if not early_plugins and module.startswith("spectramr."):
            logger.warning(
                "model_type %r is registered by %s but missing from the model name manifest, "
                "so this load paid for a full registry population. Regenerate: %s",
                value,
                module,
                REGENERATE_COMMAND,
            )
        return value

    # A name can be absent because it is wrong, or because its module failed to import
    # (a missing optional dependency drops every @register_model inside it). Say which.
    failures = get_registry_import_failures()
    detail = ""
    if failures:
        lines = "\n".join(f"  - {mod}: {err}" for mod, err in sorted(failures.items()))
        detail = (
            f"\n\nNOTE: the model catalog is INCOMPLETE — {len(failures)} module(s) failed to "
            f"import during discovery, so any model they register is missing from the list "
            f"below. Fix the import first; '{value}' may well be one of them:\n{lines}"
        )
    where = f" in {source}" if source else ""
    raise ValueError(
        f"Invalid model_type: {value!r}{where} not found in MODEL_REGISTRY "
        f"({len(MODEL_REGISTRY)} entries). Add an @register_model decorator or update "
        f"src/spectramr/models/init_registry.py. Available models: {sorted(MODEL_REGISTRY)}{detail}"
    )


__all__ = ["validate_model_type"]
