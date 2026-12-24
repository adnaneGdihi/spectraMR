"""Multi-domain builds of the data pipeline director: one sub-director per declared domain."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import torch
from torch.utils.data import DataLoader

from spectramr.config.schemas.enums import SplitRole
from spectramr.data.plane.shard import refuse_multi_domain_ranks
from spectramr.data.precision import apply_precision
from spectramr.infrastructure.builders.directors.domain_overrides import _apply_domain_overrides

logger = logging.getLogger(__name__)


#: Why no domain's chain runs on the device: the loaders are merged in host memory.
_HOST_ONLY = "the multi-domain balancer merges host batches"


def stamp_host_chains(director, sub_directors: dict[str, Any], role: str) -> None:
    """Stamp the ``role`` chains of the domains as the host chains they are, with the one warning
    an accelerator run logs for it. A domain whose build placed no chain has none to stamp."""
    placed = {n: p for n, s in sub_directors.items() if (p := s.chain_placement.get(role))}
    if not placed:
        return
    device = director.device
    kind = None if device is None else torch.device(device).type
    where = "cpu" if kind == "cpu" else f"cpu ({_HOST_ONLY})"
    if kind not in (None, "cpu"):
        logger.warning("[data] the domains' transform chains run on the CPU: %s", _HOST_ONLY)
    stages = {n: [*p.host_stages, *p.device_stages] for n, p in placed.items()}
    plane = director.split_provenance.plane or {}
    stamp = {"chain_device": where, "host_stages": stages, "device_stages": []}
    director.split_provenance = replace(
        director.split_provenance,
        plane={**plane, "chain": {**plane.get("chain", {}), role: stamp}},
    )


def build_multi_domain_dataloaders(
    director,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
) -> Any:
    """Build per-domain loaders and the ``spectramr_io.MultiDomainLoader`` over them.

    Required schema: ``data.multi_domain.enabled=true`` with at
    least two entries in ``data.multi_domain.domains``. Each entry
    may override ``data_root`` / ``index_path`` / ``dataset_type``;
    unset fields inherit from the parent data config.

    Returns:
        The ``MultiDomainLoader`` (:py:mod:`spectramr.data.builders.multi_domain_loaders`)
        that yields domain-tagged batches per the declared balancing
        strategy. The training-strategy code iterates it directly and
        never sees the underlying DataLoaders.

    Raises:
        ValueError: When ``multi_domain.enabled`` is False (caller
            should use ``build_dataloaders`` instead).
    """
    from spectramr.data.builders.multi_domain_loaders import build_balancer
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    refuse_multi_domain_ranks()
    config = director._config
    data_config = config.data if hasattr(config, "data") else config
    apply_precision(data_config)
    md = getattr(data_config, "multi_domain", None)
    if md is None or not md.enabled:
        raise ValueError(
            "build_multi_domain_dataloaders requires "
            "data.multi_domain.enabled=true. "
            "For single-domain training, use build_dataloaders()."
        )
    if data_config.groups.required_axes:
        raise ValueError(
            "data.groups.required_axes with data.multi_domain: each domain would build its "
            "own group vocabulary and the parent keeps none; declare groups on a "
            "single-corpus arm."
        )
    # No arity guard here: MultiDomainConfigSchema already refuses
    # enabled=true with fewer than two domains at construction, so a
    # second check could never fire.
    per_domain_loaders: dict[str, DataLoader] = {}
    # The union of the domains' guarded trains is what the parent's val is checked against.
    domain_train: list = []
    director._domain_train = domain_train
    domains: dict[str, Any] = {}
    weights: dict[str, float] = {}
    built: dict[str, Any] = {}
    for domain in md.domains:
        domain_settings = _apply_domain_overrides(config, domain)

        sub_director = DataPipelineDirector(domain_settings)
        train_loader, _ = sub_director.build_dataloaders(
            split_role=SplitRole.TRAINING,
            num_workers=num_workers,
            pin_memory=pin_memory,
            train_only=True,
        )
        built[domain.name] = sub_director
        domain_train += sub_director.served_records["train"]
        domains[domain.name] = sub_director.split_provenance.split_hashes
        per_domain_loaders[domain.name] = train_loader
        weights[domain.name] = domain.weight
    director.split_provenance = replace(director.split_provenance, domains=domains)
    stamp_host_chains(director, built, "train")

    training = getattr(config, "training", None)
    federated = getattr(training, "federated_config", None) if training is not None else None
    return build_balancer(
        loaders=per_domain_loaders,
        strategy=md.balancing,
        weights=weights,
        local_epochs=federated.local_epochs if federated is not None else None,
    )


def build_multi_domain_val_loader(
    director,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
    val_batch_size: int | None = None,
) -> Any:
    """Each domain's validation loader in turn, every batch tagged with its domain.

    For a balancer whose validation is per-site (``per_domain_validation``): each
    domain's overrides build its own val split, so a site is scored on its own data.
    """
    from spectramr.data.builders.multi_domain_loaders import chained_domain_loader
    from spectramr.data.splits.split_guard import guard_loader_split
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    refuse_multi_domain_ranks()
    config = director._config
    data_config = config.data if hasattr(config, "data") else config
    apply_precision(data_config)
    md = data_config.multi_domain
    missing = [d.name for d in md.domains if d.validation_index_path is None]
    if missing:
        raise ValueError(
            f"per-site validation needs multi_domain.domains[].validation_index_path; "
            f"{missing} would be scored on the pooled split"
        )
    loaders: dict[str, DataLoader] = {}
    served: dict[str, list] = {"train": [], "val": []}
    built: dict[str, Any] = {}
    for domain in md.domains:
        sub_director = DataPipelineDirector(_apply_domain_overrides(config, domain))
        _, val_loader = sub_director.build_dataloaders(
            split_role=SplitRole.TRAINING,
            num_workers=num_workers,
            pin_memory=pin_memory,
            val_shuffle=False,
            val_batch_size=val_batch_size,
            val_only=True,
        )
        loaders[domain.name] = val_loader
        built[domain.name] = sub_director
        for side, records in sub_director.served_records.items():
            served[side] += records
    # Every domain's train against every domain's val, not only its own (I10).
    split_hashes = guard_loader_split(
        SplitRole.TRAINING, **served, dataset=str(data_config.dataset_type)
    )
    director.split_provenance = replace(director.split_provenance, split_hashes=split_hashes)
    stamp_host_chains(director, built, "val")
    return chained_domain_loader(loaders)
