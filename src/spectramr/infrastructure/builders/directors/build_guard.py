"""The split guard, group sampler and provenance stamps of the data pipeline director's build."""

from __future__ import annotations

from dataclasses import replace

from spectramr.config.schemas.enums import SplitRole
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.builders.directors.build_support import _Build


def guard_and_stamp(director, build: _Build, train_ds, val_ds, split_role: SplitRole, plane=False):
    """Split guard, group sampler and stamps on the raw datasets (``plane``: a plane build)."""
    data_config, plan, route, stamps = build.data_config, build.plan, build.plan.route, build.stamps
    # Subject-disjoint splits (I10), on the raw datasets: the wrappers below hide split_records.
    from spectramr.data.splits.split_guard import guard_loader_split, served_split_records

    director.served_records = served_split_records(
        (build.train_index, build.val_index) if build.pre_split else None,
        (train_ds, val_ds),
        data_config.dataset_type,
    )
    stamps["split_hashes"] = guard_loader_split(
        split_role,
        **director.served_records,
        dataset=str(data_config.dataset_type),
        domain_train=director._domain_train,
        test=director.site_test_records,
    )
    # Guarded on both sides above; a route that is not one_sided built both, so drop it here.
    train_ds = train_ds if build.sides.train else None
    val_ds = val_ds if build.sides.val else None

    # The route tagged both splits; the vocabulary is run-level, so it is stamped here once.
    from spectramr.data.splits.group_tagging import (
        declared_group_vocabulary,
        groups_provenance,
    )

    director.group_vocabulary = declared_group_vocabulary(data_config, train_ds, val_ds)
    if director.group_vocabulary is not None:
        stamps["groups"] = groups_provenance(data_config.groups, director.group_vocabulary)
    from spectramr.data.builders import group_sampler_builder as gsb

    director.group_sampler = (
        gsb.build_group_sampler(
            data_config, train_ds, plan=SeedPlan.from_settings(director._config)
        )
        if train_ds is not None
        else None
    )
    if director.group_sampler is not None:
        stamps["group_sampler"] = gsb.group_sampler_provenance(director.group_sampler, train_ds)

    from spectramr.data.builders.unread_knobs import declared_unapplied_knobs
    from spectramr.data.layout import dataset_route_stamp
    from spectramr.data.layout_check_session import BatchLayoutCheck
    from spectramr.data.readers.read_cache import apply_reader_cache

    unapplied = declared_unapplied_knobs(data_config)
    if unapplied:
        stamps["declared_not_applied"] = unapplied
    stamps["precision"] = build.precision_stamp
    stamps["normalization"] = build.torchio_config.normalization.provenance()
    stamps["noise_gate"] = build.torchio_config.noise_gate.provenance()
    stamps["coils"] = build.torchio_config.coil_plan.provenance(route)
    stamps["reader_cache"] = apply_reader_cache(
        data_config.caching, plan.train.workers + plan.val.workers, plan.persistent_train, plane
    )

    # Not under "route": that key is the partition stamp the test-split record reads.
    waivers = data_config.layout_check.waivers()
    stamps["dataset_route"] = dataset_route_stamp(route, waivers)
    from spectramr.data.plane_spec.split_families import RUN_SEEDED

    seed_stamp = RUN_SEEDED.get(route)
    if seed_stamp is not None:
        stamps["synthetic_draws"] = seed_stamp(SeedPlan.for_data(director._config))
    director.batch_layout_check = BatchLayoutCheck(route, waivers)
    director.split_provenance = replace(director.split_provenance, **stamps)

    return train_ds, val_ds
