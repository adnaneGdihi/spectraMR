"""The plane's pre-dataset phase of a director build: refusals, split, patch plan, validated spec."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from spectramr.config.schemas.enums import SplitRole
from spectramr.infrastructure.builders.directors.wrapper_flags import optional_wrappers_declared


def refuse_whole_pool_of_a_trained_model(config: Any) -> None:
    """Raise when ``validation_fraction: 1`` would score a trained model on its own subjects.

    Every loader build passes here, so a validation-only one cannot serve that pool either.
    """
    if not config.data.split.scores_every_record:
        return
    from spectramr.core.parameter_free import class_is_parameter_free
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import get_model_class

    populate_model_registry()
    model_type = str(config.model.model_type)
    if not class_is_parameter_free(get_model_class(model_type)):
        raise ValueError(
            "data.split.validation_fraction: 1 scores every record, which only a parameter-free "
            f"model can be graded on; model.model_type {model_type!r} is trained. Use a fraction "
            "below 1."
        )


def mount_loader_chain(director, loader: Any, chain: Any, role: str, route: str) -> Any:
    """``loader`` with ``chain`` on the run device where the ``role`` placement puts it; stamps the
    applied placement into ``split_provenance.plane["chain"]``."""
    from spectramr.core.parallel_groups import dp_world_size
    from spectramr.data.plane.device_chain import chain_on_device, mount_chain

    placed = director.chain_placement[role] = mount_chain(
        loader,
        chain,
        director.chain_steps[role],
        director.chain_placement[role],
        role=role,
        device=director.device,
        route=route,
        ahead=director._config.data.loader.device_prefetch if route == "queue" else 0,
    )
    # A rank's queue starts its first pass once ``Queue.shard`` names its share.
    pops = getattr(getattr(loader, "dataset", None), "_plane_pops_patches", False)
    if pops and not chain_on_device(loader) and dp_world_size() == 1:
        loader.dataset._initialize_subjects_iterable()
    plane = director.split_provenance.plane or {}
    # A device chain counts the batches it refuses into its own stamp.
    applied = loader.device_chain.stamp if chain_on_device(loader) else placed.stamp()
    loader.chain_stamp = applied
    stamp = {**plane.get("chain", {}), role: applied}
    director.split_provenance = replace(
        director.split_provenance, plane={**plane, "chain": stamp}
    )
    return loader


def preflight_plane(
    director,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
    persistent_workers: bool | None = None,
    split_role: SplitRole = SplitRole.TRAINING,
    train_only: bool = False,
    val_only: bool = False,
) -> Any:
    """Everything ``build_dataloaders`` decides before a dataset exists, and the one owner of it
    (``spectramr audit`` calls it alone). Raises ``PlaneRefused`` for what the plane cannot serve."""
    from spectramr.data.chain.chain_plan import walk_chain
    from spectramr.data.plane import director_build as plane_build
    from spectramr.data.plane.device_placement import place_chain
    from spectramr.data.plane.patch_fit import narrow_to_patch_fit
    from spectramr.data.plane.precision_refusal import refuse_double_precision_stages
    from spectramr.infrastructure.builders.directors.build_loader_request import (
        resolve_queue_config,
    )

    config = director._config
    plane_build.refuse_unserved(config.data, optional_wrappers_declared(config.data))
    refuse_whole_pool_of_a_trained_model(config)
    build = director._prepare_build(
        num_workers, pin_memory, persistent_workers, split_role, train_only, val_only
    )
    plane_build.refuse_rewritten_data(config.data, build.data_config, build.plan)
    director.chain_steps = {
        r: tuple(walk_chain(build.torchio_config, r)) for r in ("train", "val")
    }
    director.chain_placement = {
        role: place_chain(
            director.chain_steps[role],
            role,
            device=director.device,
            data_config=build.data_config,
            patch=director.patch_plan.loader_patch,
        )
        for role in ("train", "val")
        if getattr(build.sides, role)
    }
    refuse_double_precision_stages(config.data.precision.mode, director.chain_steps)
    director.plane_spec = plane_build.validated_plane_spec(
        config,
        patch_plan=director.patch_plan,
        chain_steps=director.chain_steps,
        loader_plan=build.plan,
    )
    if build.sides.train and not build.plan.plain_loader:
        queue_config = resolve_queue_config(director, build.data_config)
        if queue_config.sampler_type != "full":  # the whole-slice route drops no subject
            build.train_index = narrow_to_patch_fit(build.train_index, queue_config)
    return build
