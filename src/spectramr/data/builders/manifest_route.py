"""The split and staging of a route whose manifest states every record it serves."""

from __future__ import annotations

import logging
from typing import Any

from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.staging.routes import stage_records

__all__ = ["split_and_staged"]

logger = logging.getLogger(__name__)


def split_and_staged(
    config: Any, route: str, index: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(train, val)`` of a manifest route's own records, with their files staged."""
    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

    if config.split.scores_every_record:
        train, val = [], index
    else:
        seed = DatasetInstantiator._partition_seed(config)
        train, val = ManifestLoader.split_records(index, config, seed)
    train, val = stage_records(config.staging, route, train, val)
    logger.info("[DATASET] %s: n_train=%d n_val=%d", route, len(train), len(val))
    return train, val
