"""The plane loaders ``DataPipelineDirector.build_dataloaders`` returns, one per route.

Only the director's ``build_dataloaders`` calls these
(``tests/architecture/test_plane_entry_callers.py``). Each route takes the director's resolved
knobs and the ``LoaderPlan``, maps the plan through ``plane_loader_kwargs`` and builds
``spectramr.data.plane`` objects. Collation is the owner's selection (``loader_collation``) built
from the plane strategies, behind the plane precision guard. What the plane cannot serve raises
``PlaneRefused`` by name; nothing degrades to another path.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.builders.loader_plan import LoaderPlan
from spectramr.data.plane.datasets.sfc_keys import wrap_declared as wrap_served
from spectramr.data.plane_spec.errors import PlaneRefused

__all__ = [
    "build_plane_train_loader",
    "build_plane_val_loader",
    "plane_collate",
    "plane_stamp",
    "refuse_rewritten_data",
    "refuse_unserved",
    "stamp_read_plan",
    "stamp_train_loader",
    "train_shuffled",
    "validated_plane_spec",
    "wrap_served",
]


#: Served wrappers: ``plane/meta_task.py``, ``plane/datasets/sfc_keys.py``, model-side ``lazy_encode``.
SERVED_WRAPPERS = ("meta_learning", "sfc_keys", "lazy_encode")
#: The refusal reasons, each naming the YAML change that makes the arm servable.
_META_KEYS = "the plane attaches keys per item; drop data.expose.* or data.meta_learning"
_WRAPPER = "the plane has no {} wrapper"
_VOLUME_BLOCKED = "no volume-blocked order; mrixfields slice_mode all_slices has no plane port"
_GROUP_BALANCED = "spectramr_io has no group-balanced order; set data.sampling.group_balanced: false"
_SITES = "a site split rewrites data; drop data.split.test_sites and data.split.holdout_site"


def refuse_unserved(data_config: Any, wrappers: tuple[str, ...]) -> None:
    """Refuse, before anything is built, what the config alone shows the plane cannot serve: a
    wrapper outside ``SERVED_WRAPPERS`` or keys over meta tasks, or a group-balanced
    order. A declared writer is checked by Rust with the rest of the spec. Per-domain builds of a
    multi-domain arm pass."""
    if {"meta_learning", "sfc_keys"} <= set(wrappers):  # the owner attaches keys per sampled task
        raise PlaneRefused("wrapper", "sfc_keys", "meta_learning", _META_KEYS)
    unserved = tuple(w for w in wrappers if w not in SERVED_WRAPPERS)
    if unserved:
        raise PlaneRefused("wrapper", unserved[0], None, _WRAPPER.format(unserved[0]))
    if data_config.sampling.group_balanced:
        raise PlaneRefused("sampler", "group_balanced", "data.sampling.group_balanced", _GROUP_BALANCED)


def refuse_rewritten_data(declared: Any, loaded: Any, plan: LoaderPlan) -> None:
    """The spec reads the settings' ``data``; a build that loads another one (a site split's
    copy) or orders by volume is refused."""
    if loaded is not declared:
        raise PlaneRefused("split", "sites", None, _SITES)
    if plan.volume_ordered:
        raise PlaneRefused("sampler", "volume_blocked", None, _VOLUME_BLOCKED)


def validated_plane_spec(settings: Any, *, patch_plan, chain_steps, loader_plan) -> Any:
    """The build's ``PlaneSpec`` from the director's own plans and walked steps, checked by Rust."""
    from spectramr.data.plane_spec import validate
    from spectramr.data.plane_spec.spec import build_plane_spec

    spec = build_plane_spec(
        settings, patch_plan=patch_plan, chain_steps=chain_steps, loader_plan=loader_plan
    )
    validate.validate_plane_spec(spec)
    return spec


def plane_stamp(spec: Any, patch_plan: Any, build: Any) -> dict[str, Any]:
    """``split_provenance.plane``: the config digest, and the host facts resolved beside it; the
    loader entries are those of the roles ``build`` constructs (``build.sides``)."""
    from spectramr.data.plane.loader_kwargs import plane_loader_stamp

    roles = tuple(role for role in ("train", "val") if getattr(build.sides, role))
    return {
        **spec.provenance(),
        "patches": patch_plan.resolution(),
        "loader": plane_loader_stamp(build.plan, roles),
    }


def train_shuffled(route: str, request: Any) -> bool:
    """Whether the train loader of ``route`` visits its dataset's items in a shuffled order."""
    if route == "queue":
        return bool(request.queue_config.shuffle_subjects_train)
    return bool(request.shuffle)


def stamp_read_plan(provenance: Any, data_config: Any, reads: dict[str, tuple[Any, bool]]) -> Any:
    """``provenance`` with ``plane["read_plan"]``: per role ``(dataset, shuffled)``, Rust's read
    plan of the dataset's index. A shuffled role whose over-read passes
    ``data.caching.max_over_read_factor`` while the reader cache cannot hold its working set raises
    ``PlaneRefused``; a dataset with no Rust index is stamped as such."""
    from dataclasses import replace

    from spectramr.data.plane_spec.validate import read_plan
    from spectramr.data.readers.read_cache import chunk_budget_bytes

    budget = chunk_budget_bytes(data_config.caching, plane=True)
    ratio = data_config.caching.max_over_read_factor
    stamp: dict[str, Any] = {"budget_bytes": budget, "max_over_read_factor": ratio}
    for role, (dataset, shuffled) in reads.items():
        index = getattr(dataset, "_core", None)
        stamp[role] = {"shuffled": shuffled, "indexed": index is not None}
        if index is not None:
            plan = read_plan(
                index, shuffled=shuffled, budget_bytes=budget, max_over_read_factor=ratio
            )
            stamp[role].update(plan)
    return replace(provenance, plane={**(provenance.plane or {}), "read_plan": stamp})


def stamp_train_loader(provenance: Any, loader: Any) -> Any:
    """``provenance`` with the plane stamp's train entries replaced by what ``loader`` applies."""
    from dataclasses import replace

    from spectramr.data.plane.loader_kwargs import applied_train_window

    stamp = dict(provenance.plane["loader"])
    for key, value in applied_train_window(loader).items():
        stamp[key] = {**stamp[key], "train": value}
    plane = {**provenance.plane, "loader": stamp}
    if hasattr(loader.dataset, "_task"):  # a MetaTaskDataset
        plane["meta_task"] = loader.dataset.provenance()
    return replace(provenance, plane=plane)


def plane_collate(data_config: Any, role: str, loader_patch: Any) -> Any:
    """The owner-selected strategy of ``role`` built from the plane classes, precision-guarded."""
    from spectramr.data.collation.strategy_selector import loader_collation
    from spectramr.data.plane import collation

    name, kwargs = loader_collation(data_config, role, loader_patch)
    if name not in collation.STRATEGIES:
        raise PlaneRefused("collate", name, None, "no plane collate strategy of that name")
    return collation.guard_collate(collation.create(name, **kwargs).collate)


def build_plane_val_loader(
    data_config: Any,
    dataset: Any,
    *,
    plan: LoaderPlan,
    batch_size: int,
    shuffle: bool,
    loader_patch: Any,
) -> Any:
    """The validation loader: every sample, in order unless ``shuffle``; the last batch kept."""
    from spectramr.data import plane
    from spectramr.data.plane.loader_kwargs import plane_loader_kwargs, with_draw_role

    loader = plane.SubjectsLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=plane_collate(data_config, "val", loader_patch),
        **plane_loader_kwargs(plan, "val"),
    )
    return with_draw_role(loader, "val")


def _refuse_order_samplers(request: Any) -> None:
    """The volume-blocked order has no plane sampler yet (``refuse_unserved`` owns the
    group-balanced one)."""
    if request.slice_sampler() is not None:
        raise PlaneRefused("sampler", "volume_blocked", None, _VOLUME_BLOCKED)


def _whole_items(request: Any, plan: LoaderPlan) -> Any:
    """The ``plain`` and ``full_slice`` routes: one item per sample, shuffled per pass."""
    from spectramr.data import plane
    from spectramr.data.plane.loader_kwargs import plane_loader_kwargs, with_draw_role

    _refuse_order_samplers(request)
    loader = plane.SubjectsLoader(
        request.dataset,
        batch_size=request.data_config.loader.batch_size,
        shuffle=request.shuffle,
        collate_fn=plane_collate(request.data_config, "train", request.loader_patch),
        **plane_loader_kwargs(plan, "train"),
    )
    return with_draw_role(loader, "train")


def _queue(request: Any, plan: LoaderPlan) -> Any:
    """Random patches from a plane ``Queue``, behind a loader that pops it on the calling thread."""
    from spectramr.data import plane
    from spectramr.data.plane.dataset_views import shape_view
    from spectramr.data.plane.loader_kwargs import plane_loader_kwargs, with_draw_role
    from spectramr.data.plane.sampler_factory import build_patch_sampler
    from spectramr.data.plane.slice_maps import plan_slice_maps
    from spectramr.data.plane_spec import queue_guards as guards
    from spectramr.data.plane_spec.prefetch_policy import resolve_subject_prefetch
    from spectramr.data.plane_spec.sampler_view import config_to_sampler_view

    _refuse_order_samplers(request)
    config = request.queue_config
    dataset = request.dataset
    n_train = guards.subject_count(dataset)
    fit = guards.patch_fit(config.patch_size, config.pads_smaller_slices)
    # Without per-record shapes the filter can load subjects through their transform, whose
    # random stages draw only inside a scope; the patch fit reads shapes, never these draws.
    with plane.draw_scope("queue.patch_fit", role="train"):
        dataset = guards.filter_patch_compatible_subjects(
            dataset, fit, plane.SubjectsDataset, shape_view(dataset)
        )
    index = getattr(dataset, "index", None)
    if isinstance(index, list) and len(index) != len(dataset):
        # ``narrow_to_patch_fit`` already dropped what the records show; a drop here has no source.
        raise PlaneRefused(
            "patches", "patch_fit_filter", None, "a built plane dataset cannot drop records"
        )
    guards.require_a_subject_fits("train", n_train, dataset, fit)
    sampler = build_patch_sampler(config_to_sampler_view(config), config.patch_size)
    guards.require_dry_iter(dataset, "train")
    guards.require_batches_per_epoch(dataset, config.samples_per_volume, config.batch_size)
    kwargs = plane_loader_kwargs(plan, "train")
    queue = plane.Queue(
        dataset,
        max_length=config.queue_length,
        samples_per_volume=config.samples_per_volume,
        sampler=sampler,
        num_workers=kwargs["num_workers"],
        shuffle_subjects=config.shuffle_subjects_train,
        shuffle_patches=config.shuffle_patches_train,
        start_background=False,
    )
    with_draw_role(queue, "train")
    queue.subject_prefetch = resolve_subject_prefetch(
        config.prefetch_factor,
        queue_length=config.queue_length,
        samples_per_volume=config.samples_per_volume,
        num_workers=kwargs["num_workers"],
    )
    queue.slice_maps = plan_slice_maps(dataset, sampler)
    loader = plane.SubjectsLoader(
        queue,
        batch_size=config.batch_size,
        num_workers=0,
        collate_fn=plane_collate(request.data_config, "train", request.loader_patch),
        pin_memory=kwargs["pin_memory"],
        # A size-1 trailing batch breaks BatchNorm; the owner's queue loader drops it too.
        drop_last=True,
    )
    return with_draw_role(loader, "train")


def _meta_tasks(request: Any, plan: LoaderPlan) -> Any:
    """A ``meta_learning`` arm's train loader: ``batch_size`` tasks of ``request.dataset`` per
    batch, stacked by torch's collate (every task has the same flat keys)."""
    from torch.utils.data import default_collate

    from spectramr.data import plane
    from spectramr.data.plane.loader_kwargs import plane_loader_kwargs, with_draw_role
    from spectramr.data.plane.meta_task import MetaTaskDataset

    _refuse_order_samplers(request)
    dataset = MetaTaskDataset.from_config(request.dataset, request.data_config.meta_learning)
    loader = plane.SubjectsLoader(
        dataset,
        batch_size=request.data_config.loader.batch_size,
        shuffle=request.shuffle,
        collate_fn=default_collate,
        **plane_loader_kwargs(plan, "train"),
    )
    return with_draw_role(loader, "train")


_ROUTES = {"plain": _whole_items, "full_slice": _whole_items, "queue": _queue}


def build_plane_train_loader(route: str, request: Any, *, plan: LoaderPlan) -> Any:
    """The train loader of ``route`` from the owner's ``TrainLoaderRequest``; the worker, pin and
    prefetch knobs come from ``plan`` through ``plane_loader_kwargs``."""
    try:
        build = _ROUTES[route]
    except KeyError:
        raise PlaneRefused("loader", route, None, "no plane train route of that name") from None
    meta = getattr(request.data_config, "meta_learning", None)
    if meta is not None and meta.enabled:
        from spectramr.data.plane import meta_task

        meta_task.refuse_queue(route)
        return _meta_tasks(request, plan)
    return build(request, plan)
