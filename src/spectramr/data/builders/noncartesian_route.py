"""The creator of the ``noncartesian_samples`` route."""

from __future__ import annotations

import logging
from typing import Any

from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.index.noncartesian_index import build_noncartesian_index
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.noncartesian_options import ROUTE, require_served
from spectramr.data.staging.routes import stage_records

__all__ = ["noncartesian_datasets"]

logger = logging.getLogger(__name__)


def noncartesian_datasets(config: Any, train_tfm: Any, val_tfm: Any) -> tuple[Any, Any]:
    """Both splits of the manifest at ``data.source.index_path``."""
    from spectramr.data.builders.dataset_instantiator import DatasetInstantiator

    del train_tfm, val_tfm  # they act on image subjects; ``require_served`` refuses declared ones
    require_served(config)
    index = build_noncartesian_index(config.source.index_path)
    if config.split.scores_every_record:
        train, val = [], index
    else:
        seed = DatasetInstantiator._partition_seed(config)
        train, val = ManifestLoader.split_records(index, config, seed)
    train, val = stage_records(config.staging, ROUTE, train, val)
    logger.info("[DATASET] %s: n_train=%d n_val=%d", ROUTE, len(train), len(val))
    dataset = PLANE.dataset("NonCartesianSamplesDataset")
    return dataset(train), dataset(val)
