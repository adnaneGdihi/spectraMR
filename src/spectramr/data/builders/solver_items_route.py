"""The creator of the ``solver_items`` route."""

from __future__ import annotations

from typing import Any

from spectramr.data.builders.manifest_route import split_and_staged
from spectramr.data.index.solver_items_index import ROUTE, build_solver_items_index
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.solver_items_options import require_items_served

__all__ = ["solver_items_datasets"]


def solver_items_datasets(config: Any, train_tfm: Any, val_tfm: Any) -> tuple[Any, Any]:
    """Both splits of the manifest at ``data.source.index_path``."""
    del train_tfm, val_tfm  # they act on image subjects; the route refuses declared ones
    require_items_served(config)
    index = build_solver_items_index(config.source.index_path)
    train, val = split_and_staged(config, ROUTE, index)
    dataset, score = PLANE.dataset("SolverItemsDataset"), config.solver_items.score
    return dataset(train, score), dataset(val, score)
