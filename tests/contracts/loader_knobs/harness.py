"""Build the train/val loaders through the production path and report what was built."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import torch
import yaml
from torch.utils.data import SequentialSampler

from spectramr.config.settings import TrainingSettings
from spectramr.core.topology import RunTopology
from spectramr.data import plane as tio
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.infrastructure.builders.context import BuilderContext
from spectramr.infrastructure.logging.provenance import describe_dataloader, worker_provenance
from spectramr.infrastructure.training.builders.data_builder import DataBuilder

SUBJECTS, EXTENT = 4, 16

BASE: dict[str, Any] = {
    "config_version": "1.0",
    "model": {"model_type": "standard_unet", "in_channels": 1, "out_channels": 1},
    "training": {"training_mode": "reconstruction", "epochs": 1},
    "optimization": {"optimizer_type": "adam", "learning_rate": 0.001},
    "logging": {"log_dir": "/tmp/logs", "tensorboard_enabled": False},
    "data": {
        "dataset_type": "synthetic",
        "loader": {"batch_size": 2, "num_workers": 0},
        "sampling": {"patch_size": [EXTENT, EXTENT, 1], "samples_per_volume": 2, "queue_length": 8},
    },
}
#: ``sampler.type: full`` sends training through the plain DataLoader, not the patch queue.
ROUTES = {"queue": {}, "dataloader": {"data.modes.train.sampler.type": "full"}}

_seq = itertools.count()


class StubSubjects(tio.SubjectsDataset):
    """Four 16x16 single-slice subjects that expose the records the split guard reads."""

    def __init__(self, tag: str) -> None:
        subjects = [
            tio.Subject(image=tio.ScalarImage(tensor=torch.zeros(1, EXTENT, EXTENT, 1)))
            for _ in range(SUBJECTS)
        ]
        super().__init__(subjects)
        self.tag = tag

    def split_records(self) -> list[dict]:
        return [
            {"primary_path": f"/{self.tag}{i}.h5", "file_id": f"{self.tag}{i}"}
            for i in range(len(self))
        ]


@dataclass
class Built:
    """What a loader-building layer exposes: observed values and the run's applied provenance."""

    observed: dict[str, Any]
    provenance: dict[str, Any]


def put(tree: dict, dotted: str, value: Any) -> None:
    *head, leaf = dotted.split(".")
    for key in head:
        tree = tree.setdefault(key, {})
    tree[leaf] = value


def settings_from(overrides: Mapping[str, Any], workdir) -> TrainingSettings:
    tree = yaml.safe_load(yaml.safe_dump(BASE))
    for path, value in overrides.items():
        put(tree, path, value)
    path = workdir / f"cfg_{next(_seq)}.yaml"
    path.write_text(yaml.safe_dump(tree))
    return TrainingSettings.from_yaml(str(path))


def _loader_facts(loader, prefix: str) -> dict[str, Any]:
    ctx = getattr(loader, "multiprocessing_context", None)
    return {
        f"{prefix}batch_size": loader.batch_size,
        f"{prefix}num_workers": loader.num_workers,
        f"{prefix}prefetch_factor": loader.prefetch_factor,
        f"{prefix}persistent_workers": loader.persistent_workers,
        f"{prefix}pin_memory": loader.pin_memory,
        f"{prefix}multiprocessing_context": None if ctx is None else ctx.get_start_method(),
        f"{prefix}timeout": loader.timeout,
    }


def _queue_facts(queue) -> dict[str, Any]:
    sampler = queue.sampler
    return {
        "num_workers": queue.num_workers,
        "prefetch_factor": queue.subject_prefetch,
        "multiprocessing_context": queue.worker_options.multiprocessing_context,
        "timeout": queue.worker_options.worker_timeout_s,
        "persistent_workers": queue.persistent_workers,
        "queue_length": queue.max_length,
        "samples_per_volume": queue.samples_per_volume,
        "sampler": type(sampler).__name__,
        "patch_size": tuple(int(v) for v in sampler.patch_size),
        "shuffle_subjects": queue.shuffle_subjects,
        "label_probabilities": getattr(sampler, "label_probabilities_dict", None),
        "probability_map": getattr(sampler, "probability_map_name", None),
    }


def production_build(
    overrides: Mapping[str, Any],
    *,
    workdir,
    route: str,
    topology: tuple[int, float | None] = (1, 64.0),
    cuda: bool = False,
    resolver=None,
) -> Built:
    """``DataBuilder`` -> ``DataPipelineDirector``, the call chain ``spectramr train`` makes."""
    settings = settings_from({**ROUTES[route], **overrides}, workdir)
    world, cpus = topology
    topo = RunTopology(
        execution_mode="slurm",
        world_size=world,
        local_world_size=world,
        num_nodes=1,
        rank=0,
        local_rank=0,
        cpus_on_node=cpus,
    )
    pair = (StubSubjects("t"), StubSubjects("v"))
    with (
        patch("spectramr.core.topology.resolve_run_topology", lambda: topo),
        patch.object(DatasetInstantiator, "create_datasets", staticmethod(lambda *a, **k: pair)),
        patch("torch.cuda.is_available", return_value=cuda),
    ):
        builder = DataBuilder(BuilderContext(config=settings))
        if resolver is not None:
            builder.with_patch_resolver(resolver)
        builder.build_train_val_loaders()
        loaders = builder.build()
    train, val = loaders["train"], loaders["val"]
    observed: dict[str, Any] = {"batch_size": train.batch_size, "pin_memory": train.pin_memory}
    if isinstance(train.dataset, tio.Queue):
        observed.update(_queue_facts(train.dataset))
    else:
        observed.update({k: v for k, v in _loader_facts(train, "").items() if k != "batch_size"})
        observed["shuffle_subjects"] = not isinstance(train.sampler, SequentialSampler)
    observed.update(_loader_facts(val, "val_"))
    provenance = {
        "data": {"train": describe_dataloader(train), "val": describe_dataloader(val)},
        "train_sampler_overrides": builder.sampler_overrides,
        "patch_plan": builder.patch_plan.record(),
        "workers": worker_provenance(builder.worker_decisions),
    }
    return Built(observed, provenance)


BUILDERS = {"production": production_build}
