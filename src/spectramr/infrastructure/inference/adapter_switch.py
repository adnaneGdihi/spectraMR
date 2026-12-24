"""Applies the bank's adapter to a model volume by volume (SPEC-LIFECYCLE-001 F11).

``AdapterSwitcher.activate`` is called once per slice by the infer batch predictor; the volume is
the cache key, so selection and a swap happen once per volume and a slice of the same volume costs
one string compare. Scan metadata is read from the batch once per volume, never per slice.

Cost: per volume host-side selection; per swap one copy and one rank-r matmul per LoRA layer.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from spectramr.core.module_utils import unwrap_model
from spectramr.data.splits.group_labels import AXIS_SOURCES
from spectramr.infrastructure.inference.adapter_bank import AdapterBank, AdapterSelectionStamp
from spectramr.infrastructure.inference.adapter_kinds import adapter_kind, read_adapter

__all__ = ["AdapterSwitcher", "scan_meta_from_batch"]

_RECORD_KEYS = sorted({k.split(".")[0] for keys in AXIS_SOURCES.values() for k in keys})


def _unwrap(value: Any) -> Any:
    """A batch-of-one field as the scalar or string the label reader takes."""
    if isinstance(value, Mapping):
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return _unwrap(value[0])
    if isinstance(value, torch.Tensor):
        item = value.reshape(-1)[0].item()
        # A float32 field strength must still equal the float64 the adapter was keyed with.
        return round(item, 6) if value.is_floating_point() else item
    return value


def scan_meta_from_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    """The group-label record keys present in ``batch``, unwrapped from their batch dimension."""
    return {k: _unwrap(batch[k]) for k in _RECORD_KEYS if k in batch}


class AdapterSwitcher:
    """One model, one bank: the adapter on the model is the one the current volume selects."""

    def __init__(self, bank: AdapterBank, model: nn.Module) -> None:
        self.bank = bank
        self.model = unwrap_model(model)
        self.provenance: dict[str, AdapterSelectionStamp] = {}
        self._volume: str | None = None
        self._current: Path | None = None
        self._loaded: dict[Path, tuple[dict[str, torch.Tensor], dict[str, Any]]] = {}
        self._layers: dict[str, Any] | None = None

    def activate(self, volume: str, batch: Mapping[str, Any]) -> None:
        """Select the adapter of ``volume`` from ``batch`` and put it on the model."""
        if volume == self._volume:
            return
        stamp = self.bank.stamp(scan_meta_from_batch(batch))
        self.provenance[volume] = stamp
        path = Path(stamp["adapter"])
        if path != self._current:
            if path not in self._loaded:
                self._loaded[path] = read_adapter(path)
            tensors, spec = self._loaded[path]
            kind = adapter_kind(spec["kind"])
            if self._layers is None:
                self._layers = kind.attach(self.model, tensors, spec)
            kind.swap(self._layers, tensors)
            self._current = path
        self._volume = volume

    def summary(self) -> dict[str, Any]:
        """The bank's setting and each volume's selection, for ``results`` and the run summary."""
        cfg = self.bank.config
        return {
            "path": cfg.path,
            "match_on": [a.value for a in cfg.match_on],
            "override": cfg.override,
            "volumes": dict(self.provenance),
        }
