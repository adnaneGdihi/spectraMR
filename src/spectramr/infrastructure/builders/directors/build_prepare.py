"""The first build phase of the data pipeline director: precision, loader plan, split, patch plan."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from spectramr.config.schemas.data.constants import is_paired_nifti_dataset_type
from spectramr.data.builders.loader_plan import loader_plan_for, manifest_pre_split
from spectramr.data.precision import apply_precision
from spectramr.infrastructure.builders.directors.build_support import _Build


def prepare_build(
    director, num_workers, pin_memory, persistent_workers, split_role, train_only, val_only
) -> _Build:
    """Precision, the loader plan, the manifest split and the patch plan; no dataset yet."""
    from spectramr.data.builders.dataset_routes import BuildSides

    # Raises when both are set.
    sides = BuildSides.of(train_only=train_only, val_only=val_only)
    config = director._config
    data_config = config.data if hasattr(config, "data") else config
    # Before any dataset is built: datasets may read files in their constructor.
    precision_stamp = apply_precision(data_config)

    # CHOKE POINT for every training loader built from this director: the worker
    # counts are ceilings clamped to this rank's share, and pin is CUDA-gated. One
    # plan resolves them all (data/builders/loader_plan.py).
    plan = loader_plan_for(
        data_config,
        getattr(director._config, "validation", None),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    route = plan.route
    director.loader_plan = plan
    director.split_provenance = replace(
        director.split_provenance, loader_plan={**plan.stamp(), "digest": plan.digest()}
    )

    # Kept for provenance and tests: what was asked for vs what will run.
    director.worker_decisions = plan.worker_decisions()

    from spectramr.data.chain.chain_config_reader import chain_config_from_settings
    from spectramr.data.index.manifest_loader import ManifestLoader

    # --- 2. Manifest Loading & Split ---

    train_index, val_index = [], []
    # Self-indexed creators take no index argument, so a pre-split there could only waste a
    # manifest parse or raise.
    _pre_split = manifest_pre_split(data_config, route)
    from spectramr.data.splits.site_split_apply import SiteSplitSink, site_split_config

    _paired = is_paired_nifti_dataset_type(data_config.dataset_type)
    data_config = site_split_config(
        data_config, split_role, pre_split=_pre_split, paired_route=_paired
    )
    _sites = SiteSplitSink(derived_few_shot_seed=_derived_few_shot_seed(config, data_config))
    director.site_test_records = _sites.test_records
    # This build's stamps; a field it does not write keeps the director's earlier value.
    stamps: dict[str, Any] = {}
    if _pre_split:
        _seed = partition_seed(config)
        stamps["partition_seed"] = _seed
        index = ManifestLoader.load_index(data_config, _seed, _sites)
        train_index, val_index = index.train, index.val
        stamps["partition"] = index.partition
        from spectramr.data.splits.site_resolver import site_resolution_provenance

        sites = site_resolution_provenance(
            data_config.split, data_config.groups, [*train_index, *val_index]
        )
        if _sites.sites is not None:
            stamps["sites"] = _sites.sites
        if _sites.few_shot is not None:
            stamps["few_shot"] = _sites.few_shot
        if sites is not None:
            stamps["site_resolution"] = sites

    # --- 2b. The patch plan, then the transforms that pad to its loader patch ---
    from spectramr.data.plane_spec.patch_plan import plan_patch, twin_enabled

    director.patch_plan = plan_patch(
        data_config.sampling,
        twin=twin_enabled(config),
        records=[*train_index, *val_index],
        auto=director.patch_resolver,
    )
    torchio_config = chain_config_from_settings(config, patch_size=director.patch_plan.loader_patch)
    return _Build(
        sides=sides,
        config=config,
        data_config=data_config,
        plan=plan,
        precision_stamp=precision_stamp,
        train_index=train_index,
        val_index=val_index,
        pre_split=_pre_split,
        stamps=stamps,
        torchio_config=torchio_config,
    )


def partition_seed(config: Any) -> int:
    """``SeedPlan.partition_seed`` from the full settings: the seed every manifest route and
    leakage replay of this config partitions with."""
    from spectramr.core.seeding import SeedPlan

    data_config = config.data if hasattr(config, "data") else config
    return SeedPlan.for_data(config).partition_seed(data_config.dataset_type)


def _derived_few_shot_seed(config: Any, data_config: Any) -> int | None:
    """``SeedPlan.few_shot_seed(dataset_type)`` when the build declares a few-shot draw."""
    if data_config.split.few_shot is None:
        return None
    from spectramr.core.seeding import SeedPlan

    return SeedPlan.for_data(config).few_shot_seed(data_config.dataset_type)
