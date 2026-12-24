"""How a build runs its loaders: workers, pin, persistence and prefetch, decided once.

``resolve_loader_plan`` is pure: topology and the CUDA fact are passed in. ``loader_plan_for``
reads them for this process; the director builds its plan through it before any dataset exists,
stamps it into ``split_provenance``, and the plane spec copies it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any

from spectramr.config.schemas.data.data_rules import train_sampler_overrides
from spectramr.config.schemas.data.loader import DEFAULT_DEVICE_PREFETCH, validate_device_prefetch
from spectramr.core.dataloader_workers import resolve_worker_options
from spectramr.core.topology import RunTopology
from spectramr.core.worker_policy import WorkerDecision, clamp_worker_count
from spectramr.data.plane_spec.prefetch_policy import resolve_plain_prefetch

__all__ = [
    "LoaderPlan",
    "loader_plan_for",
    "manifest_pre_split",
    "pin_memory_decision",
    "resolve_loader_plan",
    "train_sampler_shuffle",
]


def manifest_pre_split(data_config, route: str) -> bool:
    """Whether a build on ``route`` takes its index and split from ``ManifestLoader.load_index``.

    A self-indexed dataset type builds and splits its own records, and the image-folder route
    crawls its folder, so neither has a manifest pool. The director and the leakage audit read this.
    """
    from spectramr.data.builders.dataset_instantiator import self_indexed_dataset_types

    return data_config.dataset_type not in self_indexed_dataset_types() and route != "image_folder"


def train_sampler_shuffle(data_config) -> bool:
    """``data.modes.train.sampler.shuffle`` (config/schemas/data/modes.py); True without a modes block."""
    modes = getattr(data_config, "modes", None)
    train_mode = getattr(modes, "train", None) if modes is not None else None
    return True if train_mode is None else bool(train_mode.sampler.shuffle)


def pin_memory_decision(requested: bool | None, data_config, *, cuda_available: bool) -> bool:
    """``data.loader.pin_memory`` unless the caller overrides it, and only on a CUDA host.

    The one owner of the pin decision: the plain, queue and validation loaders all take
    their value from the plan, so an explicit argument and the config knob are gated alike.
    """
    wanted = bool(data_config.loader.pin_memory) if requested is None else bool(requested)
    return wanted and cuda_available


def _persistent_reason(requested: bool, workers: int) -> str | None:
    """Why a loader is not persistent; None when the knob and the worker count allow it."""
    if not requested:
        return "data.loader.persistent_workers=false"
    return None if workers > 0 else "num_workers=0"


def val_inherits_train_workers(data_config, val_cfg) -> bool:
    """Whether validation loads slice-level M4Raw records with the training worker count.

    Only when the arm leaves ``validation.loader.num_workers`` undeclared: a declared
    value, including 0, is the user's.
    """
    return (
        val_cfg is not None
        and getattr(data_config, "dataset_type", None) == "m4raw"
        and bool(getattr(data_config, "slice_level_records", False))
        and "num_workers" not in val_cfg.loader.model_fields_set
    )


@dataclass(frozen=True)
class LoaderPlan:
    """The resolved loader shape of one build. Frozen; ``stamp()``/``digest()`` are its record."""

    route: str
    train: WorkerDecision
    val: WorkerDecision
    persistent_train: bool
    persistent_val: bool
    pin_memory: bool
    prefetch_factor: int
    #: Declared ``data.loader.device_prefetch``; the depth that ran is ``device_feed``'s, in run_summary.json.
    device_prefetch: int
    worker_options: dict[str, Any]
    persistent_requested: bool
    #: Route serves through the plain DataLoader (no tio.Queue); the registry's ``plain_loader``.
    plain_loader: bool
    #: The train sampler shuffles (``data.modes.train.sampler.shuffle``).
    sampler_shuffle: bool
    #: Explicit ``data.sampling`` values the train sampler block replaced (report only).
    sampler_overrides: dict[str, Any]
    #: Slices of one volume are emitted together (all_slices mrixfields); the sampler must order by volume.
    volume_ordered: bool
    #: Declared ``validation.loader.device_prefetch`` (the schema default without a validation block).
    val_device_prefetch: int = DEFAULT_DEVICE_PREFETCH

    def stamp(self) -> dict[str, Any]:
        """The provenance record: what each loader was built with, and the route it serves."""
        return {
            "route": self.route,
            "train": {
                "workers": self.train.workers,
                "persistent": self.persistent_train,
            },
            "val": {
                "workers": self.val.workers,
                "persistent": self.persistent_val,
                "device_prefetch": self.val_device_prefetch,
            },
            "pin_memory": self.pin_memory,
            "prefetch_factor": self.prefetch_factor,
            "device_prefetch": self.device_prefetch,
            "sampler": {
                "plain_loader": self.plain_loader,
                "shuffle": self.sampler_shuffle,
                "volume_ordered": self.volume_ordered,
                "overrides": self.sampler_overrides,
            },
        }

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.stamp(), sort_keys=True).encode()).hexdigest()

    def worker_decisions(self) -> dict[str, dict[str, Any]]:
        """The per-role record the director exposes as ``worker_decisions``."""
        return {
            "train": {
                **replace(self.train, persistent=self.persistent_train).to_dict(),
                "persistent_reason": _persistent_reason(
                    self.persistent_requested, self.train.workers
                ),
                **self.worker_options,
            },
            "val": {
                **replace(self.val, persistent=self.persistent_val).to_dict(),
                "persistent_reason": _persistent_reason(
                    self.persistent_requested, self.val.workers
                ),
                **self.worker_options,
            },
        }


def resolve_loader_plan(
    *,
    route: str,
    data_config,
    val_cfg,
    num_workers: int | None,
    pin_memory: bool | None,
    persistent_workers: bool | None,
    topology: RunTopology,
    cuda_available: bool,
    plain_loader: bool,
) -> LoaderPlan:
    """Resolve the train and validation loader shape from config, topology and the CUDA fact.

    ``num_workers=None`` reads ``data.loader.num_workers``; ``persistent_workers=None`` reads
    ``data.loader.persistent_workers``. Both counts are ceilings clamped to this rank's share.
    """
    reserved = int(data_config.loader.reserved_cores)
    declared_train = data_config.loader.num_workers if num_workers is None else num_workers
    train = clamp_worker_count(declared_train, topology, role="train", reserved_cores=reserved)

    declared_val = int(val_cfg.loader.num_workers) if val_cfg is not None else 0
    if val_inherits_train_workers(data_config, val_cfg):
        declared_val = int(data_config.loader.num_workers)
    val = clamp_worker_count(declared_val, topology, role="val", reserved_cores=reserved)

    persistent = (
        bool(data_config.loader.persistent_workers)
        if persistent_workers is None
        else bool(persistent_workers)
    )
    return LoaderPlan(
        route=route,
        train=train,
        val=val,
        persistent_requested=persistent,
        plain_loader=plain_loader,
        sampler_shuffle=train_sampler_shuffle(data_config),
        sampler_overrides=train_sampler_overrides(data_config),
        volume_ordered=data_config.dataset_type == "mrixfields"
        and data_config.mrixfields.slice_mode == "all_slices",
        persistent_train=persistent and train.workers > 0,
        persistent_val=persistent and val.workers > 0,
        pin_memory=pin_memory_decision(pin_memory, data_config, cuda_available=cuda_available),
        prefetch_factor=resolve_plain_prefetch(data_config.loader.prefetch_factor),
        device_prefetch=validate_device_prefetch(data_config.loader.device_prefetch),
        worker_options=resolve_worker_options(
            data_config.loader.multiprocessing_context, data_config.loader.worker_timeout_s
        ).as_dict(),
        val_device_prefetch=validate_device_prefetch(
            val_cfg.loader.device_prefetch if val_cfg is not None else DEFAULT_DEVICE_PREFETCH
        ),
    )


def loader_plan_for(
    data_config,
    val_cfg,
    *,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
    persistent_workers: bool | None = None,
) -> LoaderPlan:
    """The plan of this process: its route's creator, this rank's topology and whether its accelerator pins host memory."""
    from spectramr.core.device_backend.registry import current_accelerator_backend
    from spectramr.core.topology import resolve_run_topology
    from spectramr.data.builders.dataset_routes import get_dataset_creator
    from spectramr.data.staging.routes import route_for

    route = route_for(data_config)
    creator = get_dataset_creator(route)
    backend = current_accelerator_backend()
    return resolve_loader_plan(
        route=route,
        data_config=data_config,
        val_cfg=val_cfg,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        topology=resolve_run_topology(),
        cuda_available=backend is not None and backend.pins_host_memory,
        plain_loader=bool(creator is not None and creator.plain_loader),
    )
