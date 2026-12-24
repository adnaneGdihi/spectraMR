"""What the runner compares between stages: one checksum per weight part, and the stage view."""

from collections.abc import Mapping
from typing import Any

from spectramr.core.validation_fingerprint import input_fingerprint
from spectramr.infrastructure.checkpointing.frozen_guard import StageView


def state_checksum(state_dict: Mapping[str, Any]) -> str:
    """One checksum of a state dict, keys in sorted order; one host transfer."""
    return input_fingerprint(*(state_dict[n] for n in sorted(state_dict)))


def _digest(state: Mapping[str, Any]) -> dict[str, str]:
    """One checksum per weight part."""
    parts = dict(state["models"])
    if state.get("ema"):
        parts["ema"] = state["ema"]["generator"]
    return {k: state_checksum(sd) for k, sd in parts.items()}


def stage_view(state: Mapping[str, Any]) -> StageView:
    """What the no-op rule compares: weight checksums, ``ops`` keys, and recorded lifecycle facts."""
    manifest = state["meta"]["manifest"]
    lifecycle = manifest.get("lifecycle", {})
    facts = {
        f"lifecycle.{k}={lifecycle[k]}" for k in ("released_part", "adapter_key") if k in lifecycle
    }
    return StageView(
        trainable=_digest(state),
        ops=tuple(state.get("ops", {})),
        sections=frozenset(manifest) | facts,
    )
