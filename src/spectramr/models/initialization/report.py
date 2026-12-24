"""What ``model.initialization`` did to one model: the provenance record and the weight hash."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn.parameter import UninitializedParameter

__all__ = ["InitializationReport", "initial_weights_sha256", "unhashable_reason"]


def unhashable_reason(model: nn.Module) -> str | None:
    """Why the weights have no value to hash yet (meta or lazy parameters), or ``None``."""
    for name, param in model.named_parameters():
        if isinstance(param, UninitializedParameter):
            return f"{name} is an uninitialised lazy parameter"
        if param.is_meta:
            return f"{name} is on the meta device"
    return None


def initial_weights_sha256(model: nn.Module) -> str:
    """SHA-256 (16 hex chars) over every named parameter, in sorted-name order.

    One-time and outside the loop, so the per-parameter host copy is acceptable here.
    The caller checks :func:`unhashable_reason` first.
    """
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
        tensor = param.detach().cpu()
        if tensor.dtype == torch.bfloat16:  # NumPy has no bfloat16; widening is exact
            tensor = tensor.float()
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()[:16]


@dataclass(frozen=True)
class InitializationReport:
    """The applied half of ``provenance.initialization``.

    ``initial_weights_sha256`` hashes the weights after initialisation and BEFORE any
    warm-start or resume restore, so it is the run's initial point only for an arm with no
    ``model.checkpoint_path`` and no resume.
    """

    role: str
    scheme: str
    resolved: Mapping[str, Any]
    stream_seed: int | None
    reinitialised: Mapping[str, int]
    reinitialised_numel: int
    #: reason -> qualified parameter names; reasons: protected, parametrized, frozen,
    #: unregistered_subclass, bias_kept.
    skipped: Mapping[str, tuple[str, ...]]
    protected: Mapping[str, str]
    #: ``None`` only when the weights had no value yet; ``unhashed_reason`` says why.
    initial_weights_sha256: str | None
    unhashed_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready copy."""
        return {
            "role": self.role,
            "scheme": self.scheme,
            "resolved": {
                k: list(v) if isinstance(v, tuple) else v for k, v in self.resolved.items()
            },
            "stream_seed": self.stream_seed,
            "reinitialised": dict(self.reinitialised),
            "reinitialised_numel": int(self.reinitialised_numel),
            "skipped": {k: list(v) for k, v in self.skipped.items()},
            "protected": dict(self.protected),
            "initial_weights_sha256": self.initial_weights_sha256,
            "unhashed_reason": self.unhashed_reason,
        }
