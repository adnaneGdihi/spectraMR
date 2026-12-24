"""The release model card, built from the checkpoint manifest (SPEC-LIFECYCLE-001 I9).

Reuses ``models.model_cards.ModelCard`` and its markdown renderer; there is no second card class.
"""

import json
from collections.abc import Mapping
from typing import Any

from spectramr.infrastructure.checkpointing.manifest import (
    DECLARED_NONE,
    DEFAULTED,
    MANIFEST_SECTIONS,
)
from spectramr.models.model_cards import ModelCard


class DefaultedManifestError(ValueError):
    """The manifest carries a ``"defaulted"`` field, so no card may be published from it."""


def _find_defaulted(value: Any, path: str) -> str | None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if (hit := _find_defaulted(item, f"{path}.{key}")) is not None:
                return hit
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            if (hit := _find_defaulted(item, f"{path}[{i}]")) is not None:
                return hit
    elif value == DEFAULTED:
        return path
    return None


def _plain(body: Any) -> Any:
    """Key-sorted, JSON-plain copy so the card is byte-stable for one manifest."""
    return json.loads(json.dumps(body, sort_keys=True, default=str))


def model_card_from_manifest(
    manifest: Mapping[str, Any], ops: Mapping[str, Any] | None = None
) -> ModelCard:
    """Build the card from the manifest sections and the ``ops`` records, nothing else.

    A section or fact the checkpoint does not carry is reported as ``declared-none``, never
    guessed. Raises ``DefaultedManifestError`` when any field reads ``"defaulted"``. Host-side,
    once per card, no tensors touched (not measured: not a hot path).
    """
    if (where := _find_defaulted(manifest, "manifest")) is not None:
        raise DefaultedManifestError(f"{where} is 'defaulted'; recover it before publishing a card")
    run = manifest.get("run", {})
    versions = run.get("library_versions", {})
    card = ModelCard(
        model_name=str(run.get("run_id", DECLARED_NONE)),
        model_type=DECLARED_NONE,  # the manifest records no model type
        version=str(versions.get("spectramr", DECLARED_NONE)),
    )
    card.metadata.created_date = (
        DECLARED_NONE  # a wall-clock stamp would make the card non-deterministic
    )
    card.metadata.license = DECLARED_NONE
    card.metadata.framework = (
        f"PyTorch {versions['torch']}" if "torch" in versions else DECLARED_NONE
    )
    provenance: dict[str, Any] = {
        name: _plain(manifest.get(name, DECLARED_NONE)) for name in MANIFEST_SECTIONS
    }
    provenance["ops"] = _plain(ops) if ops else DECLARED_NONE
    card.add_additional_info("provenance", provenance)
    return card


__all__ = ["DefaultedManifestError", "model_card_from_manifest"]
