"""The director's ``LoaderPlan`` as plane ``SubjectsLoader`` kwargs, and the record of the mapping.

The plane's workers are threads of one process: ``num_workers`` is the thread count and
``workers x prefetch_factor`` batches is the window a pass keeps in flight. ``pin_memory`` (already
CUDA-gated by the plan) becomes the pass's pin: one pinned slab per batch. Persistence, the worker
start method and the stall timeout configure worker processes, which the plane does not start:
they are recorded as not applicable, never passed. The seed is not a kwarg either: each pass reads
the active draw scope, else the installed ``SeedPlan`` (``plane/draws.py``), when it starts, and
folds in the loader's ``draw_role``, which :func:`with_draw_role` sets.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.builders.loader_plan import LoaderPlan

__all__ = [
    "NOT_APPLICABLE",
    "applied_train_window",
    "plane_loader_kwargs",
    "plane_loader_stamp",
    "with_draw_role",
]

#: What the stamp records for a worker-process knob the plane's threads do not read.
NOT_APPLICABLE = "threads, not applicable"

_ROLES = ("train", "val")


def plane_loader_kwargs(plan: LoaderPlan, role: str) -> dict[str, Any]:
    """``SubjectsLoader`` kwargs of ``role`` ("train" or "val"); every key is one it accepts.

    ``prefetch_factor`` is passed only with threads: the loader refuses it on the calling thread.
    """
    if role not in _ROLES:
        raise ValueError(f"plane loader role {role!r}; valid: {_ROLES}")
    workers = getattr(plan, role).workers
    kwargs: dict[str, Any] = {"num_workers": workers, "pin_memory": plan.pin_memory}
    if workers:
        kwargs["prefetch_factor"] = plan.prefetch_factor
    return kwargs


def with_draw_role(target: Any, role: str) -> Any:
    """``target`` (a plane loader or queue) drawing from ``role``'s stream; torchio's signatures
    have no slot for it, so it is set here, before the first pass."""
    if role not in _ROLES:
        raise ValueError(f"plane loader role {role!r}; valid: {_ROLES}")
    target.draw_role = role
    return target


def plane_loader_stamp(plan: LoaderPlan, roles: tuple[str, ...] = _ROLES) -> dict[str, Any]:
    """What each plan field became on the plane for the loaders of ``roles``, for
    ``split_provenance``."""
    return {
        "workers": "threads of one process",
        "threads": {role: getattr(plan, role).workers for role in roles},
        "prefetch_factor": {
            role: plan.prefetch_factor if getattr(plan, role).workers else None for role in roles
        },
        "window": {role: getattr(plan, role).workers * plan.prefetch_factor for role in roles},
        "window_unit": dict.fromkeys(roles, "batches"),
        "pin_memory": "one pinned slab per batch, in the pass" if plan.pin_memory else False,
        "device_prefetch": plan.device_prefetch,
        "val_device_prefetch": plan.val_device_prefetch,
        "persistent_workers": {"requested": plan.persistent_requested, "applied": NOT_APPLICABLE},
        "multiprocessing_context": NOT_APPLICABLE,
        "worker_timeout_s": NOT_APPLICABLE,
        "seed": "draw scope, else the installed SeedPlan's data_sample stream, keyed by role and pass",
    }


def applied_train_window(loader: Any) -> dict[str, Any]:
    """The stamp's train entries as the built loader applies them; on the queue route the window is
    the queue's subject loader's, in subject visits (``Queue.subject_prefetch``)."""
    queue = loader.dataset if getattr(loader.dataset, "_plane_pops_patches", False) else None
    if queue is not None:
        workers, prefetch, unit = queue.num_workers, queue.subject_prefetch, "subject visits"
    else:
        workers, prefetch, unit = loader.num_workers, loader.prefetch_factor, "batches"
    return {"prefetch_factor": prefetch, "window": workers * (prefetch or 1), "window_unit": unit}
