"""The plan sections that are not about the data itself: collate, loader, precision, seeds, writers.

Owners: collate ``data.collation.strategy_selector``; loader ``data.builders.loader_plan``;
precision ``data.precision.plan_for``; seeds ``core.seeding.SeedPlan``; writers
``data.modes.infer.output``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.loader_plan import LoaderPlan, loader_plan_for
from spectramr.data.collation.strategy_selector import CollationStrategySelector
from spectramr.data.plane_spec.canonical import plain
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.twin_patches import loader_patch
from spectramr.data.precision import plan_for


def collate_section(settings: Any, patch: dict[str, Any]) -> dict[str, Any]:
    data = settings.data
    by_role, names = {}, {}
    for role in ("train", "val"):
        name, kwargs = CollationStrategySelector.select_strategy(
            config=data.collation,
            dataset_type=data.dataset_type,
            enable_slab_mode=bool(data.sampling.enable_slab_mode),
            patch_size=loader_patch(patch),
            role=role,
        )
        names[role] = name
        by_role[role] = plain(kwargs, f"collate.{role}")
    if len(set(names.values())) != 1:
        raise PlaneRefused(
            "collate", names["train"], None, f"one strategy per spec; the roles chose {names}"
        )
    return {"strategy": names["train"], "by_role": by_role}


#: Fields of the loader plan that are facts of this process (its CPUs, ranks, CUDA device). The
#: loader decides them when it is built, so they stay out of the hashed plan.
_HOST_LOADER_FIELDS = frozenset(
    {"train", "val", "pin_memory", "persistent_train", "persistent_val"}
)


#: Declared loader knobs that place workers on this host's CPUs; they cannot change a batch.
_HOST_DECLARED = frozenset({"worker_affinity"})


#: Resolved worker options that are this host's CPU placement, not a batch input.
_HOST_WORKER_OPTIONS = frozenset({"worker_affinity_cpus"})


def loader_section(settings: Any, loader_plan: LoaderPlan | None) -> dict[str, Any]:
    """``loader_plan`` is the director's (``DataPipelineDirector.loader_plan``); without one the
    owner resolves this process's plan. Only the config-derived fields are recorded."""
    data = settings.data
    plan = loader_plan or loader_plan_for(data, getattr(settings, "validation", None))
    config_fields = {
        k: v for k, v in dataclasses.asdict(plan).items() if k not in _HOST_LOADER_FIELDS
    }
    if "worker_options" in config_fields:
        config_fields["worker_options"] = {
            k: v for k, v in config_fields["worker_options"].items() if k not in _HOST_WORKER_OPTIONS
        }
    return {
        "declared": {
            k: v for k, v in plain(data.loader, "data.loader").items() if k not in _HOST_DECLARED
        },
        "plan": plain(config_fields, "loader.plan"),
    }


def precision_section(settings: Any) -> dict[str, Any]:
    return plain(plan_for(settings.data).provenance(), "precision")


def seeds_section(settings: Any) -> dict[str, Any]:
    stamp = SeedPlan.from_settings(settings).provenance()
    keys = (
        "master",
        "split",
        "rule_version",
        "formula",
        "overrides",
        "strict_admission",
        "streams",
    )
    return {
        **plain({k: stamp[k] for k in keys}, "seeds"),
        "determinism": stamp["determinism"]["mode"],
    }


def writers_section(settings: Any) -> tuple[dict[str, Any], ...]:
    modes = settings.data.modes
    infer = None if modes is None else modes.infer
    output = None if infer is None else infer.output
    if output is None:
        return ()
    if output.format == "dicom":
        return ()  # spectramr_io.write encodes it, not the plane (WriterService.write_dicom_series)
    fields = set(type(output).model_fields) - {"format", "dicom_identity"}
    options = {n: getattr(output, n) for n in type(output).model_fields if n in fields}
    return ({"kind": str(output.format), "options": plain(options, "writers")},)
