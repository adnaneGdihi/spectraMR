"""One builder per plan section; each calls the owner that already resolves it, none re-derives.

Owners: precision ``data.precision.plan_for``; patches ``data.plane_spec.patch_plan.plan_patch``;
chain ``data.chain.chain_config_reader`` and ``chain_plan.walk_chain``; datasets
``data.staging.routes.route_for`` and ``data.staging.plane_sources``. The collate, loader, precision,
seeds and writers builders live in ``runtime_sections``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import ChainStep, walk_chain
from spectramr.data.chain.normalization_plan import dataset_normalization_options
from spectramr.data.index.paired_partition import declares_test_set_in
from spectramr.data.plane_spec.canonical import declared_data, plain, plain_plan
from spectramr.data.plane_spec.coil_plan import loader_mode_of
from spectramr.data.plane_spec.errors import PlaneRefused, unserved_dataset
from spectramr.data.plane_spec.normalization_rule import checked_chain_config
from spectramr.data.plane_spec.patch_plan import PatchPlan, plan_patch, twin_enabled
from spectramr.data.plane_spec.runtime_sections import (  # noqa: F401  (public names of this module)
    _HOST_LOADER_FIELDS,
    CollationStrategySelector,
    collate_section,
    loader_section,
    precision_section,
    seeds_section,
    writers_section,
)
from spectramr.data.plane_spec.scanner_twin_options import ROUTE as TWIN_ROUTE
from spectramr.data.plane_spec.settings_options import (
    cine_options_of,
    preprocessed_options_of,
    quantitative_options_of,
)
from spectramr.data.plane_spec.split_families import RUN_SEEDED, SPLIT_FAMILIES
from spectramr.data.plane_spec.twin_patches import loader_patch, twin_patches
from spectramr.data.precision import plan_for, precision_options
from spectramr.data.staging.plane_sources import PLANE_SOURCES, UNPAIRED_TRAINING, PlaneSource
from spectramr.data.staging.routes import route_for

#: Plan role -> the owner's chain role. The owner builds two chains; the held-out test loader
#: resolves to validation (pipelines/make_resolve.py) and inference reads the val chain.
CHAIN_ROLE_OF = {"train": "train", "validation": "val", "test": "val", "inference": "val"}

#: ``data`` blocks that belong to another section of the plan.
_ELSEWHERE = frozenset(
    {"loader", "sampling", "collation", "precision", "modes", "processing", "augmentation"}
    | {"scan_import"}
)


def patches_section(settings: Any, patch_plan: PatchPlan | None, records: Any) -> dict[str, Any]:
    """The config-derived part of the patch plan; the resolution is stamped beside the digest.

    Raises:
        PlaneRefused: a twin or ``patch_size: auto`` arm, whose loader patch is data-derived.
    """
    sampling = settings.data.sampling
    if sampling.patch_size == "auto":
        raise PlaneRefused("patches", "auto", None, "an auto patch is resolved on the host")
    if twin_enabled(settings):
        return twin_patches(settings, sampling, patch_plan)
    plan = patch_plan or plan_patch(sampling, twin=False, records=records)
    return {"plan": plan.plan_record()}


#: Containers whose members are stages of their own (the torchio and plane API names).
_MEMBERS = {"Compose": lambda t: t.transforms, "OneOf": lambda t: tuple(t.transforms_dict)}


def _stage(transform: Any, slot: str, placement: str, options: dict) -> dict[str, Any]:
    """One built transform as a stage: its class name, the row that appended it, its members."""
    kind = type(transform).__name__
    members = _MEMBERS.get(kind, lambda t: ())(transform)
    return {
        "kind": kind,
        "slot": slot,
        "placement": placement,
        "options": options,
        "stages": tuple(_stage(m, slot, placement, {}) for m in members),
    }


def _chain_role(config: Any, role: str, steps: tuple[ChainStep, ...]) -> dict[str, Any]:
    """The ``role`` chain as the owner built it; a row's arguments live in ``config``."""
    stages: list[dict] = []
    for step in steps:
        options = [plain_plan(kw, f"{step.slot}.{name}") for name, kw in step.declared]
        options = options or [{}] * len(step.transforms)
        for transform, opts in zip(step.transforms, options, strict=True):
            stages.append(_stage(transform, step.slot, step.placement.value, opts))
    return {
        "owner_role": role,
        "stages": tuple(stages),
        "config": plain_plan(config, "chain.config"),
        "normalization": plain(config.normalization, "chain.normalization"),
        "coil": plain(config.coil_plan, "chain.coil"),
    }


def chain_section(
    settings: Any, patch: dict[str, Any], steps: Mapping[str, tuple[ChainStep, ...]] | None
) -> dict[str, Any]:
    """``steps`` are the director's walked chains (``DataPipelineDirector.chain_steps``); only a
    caller with no built chain (an audit, a test) walks them here."""
    config = checked_chain_config(settings, loader_patch(patch))
    owners = set(CHAIN_ROLE_OF.values())
    steps = steps or {role: tuple(walk_chain(config, role)) for role in owners}
    built = {role: _chain_role(config, role, steps[role]) for role in owners}
    return {role: built[owner] for role, owner in CHAIN_ROLE_OF.items()}


def _coil_plan(settings: Any, patch: dict[str, Any] | None) -> Any:
    """The director's coil plan: the chain config's own resolution, not a copy of it. It takes the
    spec's loader patch, so an ``auto`` patch with no plan refuses here as it does in the loader."""
    planned = None if patch is None else loader_patch(patch)
    return chain_config_from_settings(settings, patch_size=planned).coil_plan


def _kspace_options(
    settings: Any, *, validation: bool, patch: dict[str, Any] | None
) -> dict[str, Any]:
    """fastMRI: the coil handoff the instantiator makes, and the maps on the validation side only."""
    from spectramr.data.plane_spec.dataset_options import fastmri_options
    from spectramr.data.plane_spec.rules import rule

    data = settings.data
    mode, obeyed = _coil_plan(settings, patch).handoff("kspace")
    _, pairs = fastmri_options(
        obeyed,
        mode,
        maps=validation and data.coils.keep_measurement != "off",
        rss_volume_pairing=rule("dataset.rss_volume_pairing").value,
        domain_mix=data.domain.file_mix,
        image_domain_crop_or_pad=data.processing.image_domain_crop_or_pad,
        precision=plan_for(data),
        inert={
            **dataset_normalization_options(data.processing),
            "num_virtual_coils": data.coils.num_virtual_coils,
            "svd_calibration_lines": getattr(data.coils, "svd_calibration_lines", None),
        },
    )
    return dict(pairs)


def _m4raw_options(
    settings: Any, *, validation: bool, patch: dict[str, Any] | None
) -> dict[str, Any]:
    """M4Raw: the split the instantiator builds, from config alone; an unserved option refuses."""
    from spectramr.data.plane_spec.dataset_options import refuse_inert_chain_options
    from spectramr.data.plane_spec.m4raw_dataset_options import (
        m4raw_options,
        m4raw_split,
        m4raw_unserved,
    )

    data = settings.data
    roots = {
        "coil_maps_root": data.coil_maps_root,
        "nex_shift_root": data.nex_shift_root,
        "noise_covariance_root": data.noise_covariance_root,
    }
    kw = m4raw_split(
        data,
        validation=validation,
        run_seed=_pair_draw_root(settings),
        coil_plan=_coil_plan(settings, patch),
        roots=roots,
    )
    refuse_inert_chain_options(
        "M4RawRepetitionDataset",
        kw["normalize_kspace"],
        loader_mode_of(kw),
        **{k: kw[k] for k in ("kspace_percentile", "log_scaling")},
        num_virtual_coils=kw["num_virtual_coils"],
        svd_mode=False,
    )
    for name, value in m4raw_unserved(kw)[:1]:
        raise PlaneRefused(
            "dataset", PLANE_SOURCES["m4raw"].kind, name, f"{name}={value!r} is not ported yet"
        )
    return dict(
        m4raw_options(kw, precision=plan_for(data), vendor_map=data.multi_contrast.vendor_map)
    )


def _precision_only(
    settings: Any, *, validation: bool, patch: dict[str, Any] | None
) -> dict[str, Any]:
    """NIfTI and slice families pass the precision pair and nothing else."""
    return dict(precision_options(plan_for(settings.data)))


def _contrast_aware_options(
    settings: Any, *, validation: bool, patch: dict[str, Any] | None
) -> dict[str, Any]:
    """Paired NIfTI: ``ContrastAwarePairedDataset`` as the instantiator builds it; under unpaired
    training the training split is ``UnpairedDomainDataset`` at its constructor's retry limit."""
    from spectramr.data.plane_spec.dataset_options import contrast_aware_options, unpaired_options

    plan = plan_for(settings.data)
    if _source("contrast_aware_paired", settings.data, validation) == UNPAIRED_TRAINING:
        from spectramr.data.plane.datasets.unpaired import UnpairedDomainDataset

        limit = inspect.signature(UnpairedDomainDataset).parameters["max_skip_attempts"].default
        return dict(unpaired_options(max_skip_attempts=limit, precision=plan))
    return dict(contrast_aware_options(skip_nan_samples=True, precision=plan))


def _source(route: str, data: Any, validation: bool) -> PlaneSource:
    """The source of one side: unpaired training swaps the paired training split's."""
    if route == "contrast_aware_paired" and not validation and data.pairing.unpaired_training:
        return UNPAIRED_TRAINING
    return PLANE_SOURCES[route]


#: Route -> the options its plane shell passes ``DatasetIndex``, derived from the settings by the
#: same function the shell calls. A route not listed here is refused by name, never sent raw.
DATASET_OPTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "kspace": _kspace_options,
    "m4raw": _m4raw_options,
    **dict.fromkeys(
        (
            "nifti",
            "nifti_paired",
            "dicom",
            "npy_slice",
            "bids_paired",
            "png_paired",
            "field_ref",
            "fmri",
        ),
        _precision_only,
    ),
    "cine": cine_options_of,
    "contrast_aware_paired": _contrast_aware_options,
    "quantitative": quantitative_options_of,
    "preprocessed": preprocessed_options_of,
}


def _pair_draw_root(settings: Any) -> int:
    """The root of the M4Raw repetition-pair draw: the plan's ``data_sample`` root."""
    from spectramr.core.seeding import data_sample_root

    return data_sample_root(settings)


def run_seed(settings: Any) -> int:
    """The ``run_seed`` option of a ``RUN_SEEDED`` route: the split root of the run's ``SeedPlan``."""
    from spectramr.core.seeding import SeedPlan
    from spectramr.data.plane_spec.family_options import pde_run_seed

    return pde_run_seed(SeedPlan.for_data(settings))


def datasets_section(
    settings: Any, patch: dict[str, Any] | None = None
) -> tuple[dict[str, Any], ...]:
    """One item per role group: training, then validation (and test) with the maps they carry."""
    data = settings.data
    route = route_for(data)
    derive = DATASET_OPTIONS.get(route)
    if derive is None and route not in SPLIT_FAMILIES:
        raise unserved_dataset(route, route)

    def item(roles: tuple[str, ...], validation: bool) -> dict[str, Any]:
        if route in SPLIT_FAMILIES:
            precision = plan_for(data)
            seeded = {"run_seed": run_seed(settings)} if route in RUN_SEEDED else {}
            derive_split = SPLIT_FAMILIES[route]
            kind, options = derive_split(data, validation=validation, precision=precision, **seeded)
        else:
            source = _source(route, data, validation)
            kind = source.kind
            options = source.options(derive(settings, validation=validation, patch=patch).items())
        return {
            "declared": declared,
            "kind": kind,
            "route": route,
            "roles": roles,
            "options": plain(dict(options), f"dataset.{route}"),
        }

    # Another route does not read the simulator's block, so its options stay out of that plan.
    unread = _ELSEWHERE if route == TWIN_ROUTE else _ELSEWHERE | {TWIN_ROUTE}
    declared = declared_data(data, unread)
    val_roles = ("validation", *(("test",) if declares_test_set_in(data) else ()))
    return (item(("train",), False), item(val_roles, True))
