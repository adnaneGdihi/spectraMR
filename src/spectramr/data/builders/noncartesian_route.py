"""The creator of the ``noncartesian_samples`` route."""

from __future__ import annotations

from typing import Any

from spectramr.data.builders.manifest_route import split_and_staged
from spectramr.data.index.noncartesian_index import build_noncartesian_index
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.noncartesian_options import ROUTE, require_served

__all__ = ["noncartesian_datasets"]


def noncartesian_datasets(config: Any, train_tfm: Any, val_tfm: Any) -> tuple[Any, Any]:
    """Both splits of the manifest at ``data.source.index_path``."""
    del train_tfm, val_tfm  # they act on image subjects; ``require_served`` refuses declared ones
    require_served(config)
    index = build_noncartesian_index(config.source.index_path)
    train, val = split_and_staged(config, ROUTE, index)
    dataset = PLANE.dataset("NonCartesianSamplesDataset")
    return dataset(train), dataset(val)
