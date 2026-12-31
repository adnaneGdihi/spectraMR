"""The mixed builds of the data pipeline director: simulated and real training batches in one run,
or batches of two simulated item kinds (``scanner_twin.item_mix``)."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from spectramr.config.schemas.data.mixed import PAIRED_ROUTE, real_data_config
from spectramr.config.schemas.data.simulated_input import simulated_pixel
from spectramr.config.schemas.enums import SplitRole
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.builders.context import BuilderContext

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from spectramr.data.plane.datasets.real_sessions import RealSessionDataset

__all__ = [
    "build_kind_mixed_dataloaders",
    "build_mixed_dataloaders",
    "kind_settings",
    "real_settings",
]


def real_settings(config: Any) -> Any:
    """The run's settings with ``data.mixed.real`` as their data block."""
    return config.model_copy(update={"data": real_data_config(config.data)})


def _side_director(director: Any, config: Any) -> Any:
    """A director of its own for the second source of a mixed epoch, built from ``config``."""
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    return DataPipelineDirector(BuilderContext(config=config, device=director.device))


def build_mixed_dataloaders(director: Any, **simulated: Any) -> tuple[Any, Any]:
    """``(MixedLoader, simulated validation loader)``. ``simulated``: arguments of ``build_dataloaders``.

    The run's own data block is built as without ``mixed``, so validation, the condition controller
    and the held-out test pass are the simulated run's. ``data.mixed.real`` is built by a director of
    its own, for its training records only. The two sides' records are guarded as one split.
    """
    from spectramr.data.plane.mixed_loader import REAL, SIMULATED, MixedLoader
    from spectramr.data.plane.simulated_input import SimulatedInput
    from spectramr.data.plane_spec.scanner_twin_line_axis import declared_line_axis
    from spectramr.data.plane_spec.scanner_twin_scale import scale_record
    from spectramr.data.splits.split_guard import guard_loader_split

    config = director._config
    if config.data.mixed is None:
        return build_kind_mixed_dataloaders(director, **simulated)
    train, val = director.build_dataloaders(split_role=SplitRole.TRAINING, **simulated)
    if config.data.mixed.real is None:
        return _mix_sessions(director, config, train, simulated.get("val_batch_size")), val
    side = _side_director(director, real_settings(config))
    real, director.real_val_loader = side.build_dataloaders(
        split_role=SplitRole.TRAINING,
        train_only=not config.data.mixed.validate_real,
        val_batch_size=simulated.get("val_batch_size"),
    )
    served = {
        name: [*director.served_records[name], *side.served_records[name]]
        for name in ("train", "val")
    }
    name = f"{config.data.dataset_type}+{side._config.data.dataset_type}"
    hashes = guard_loader_split(SplitRole.TRAINING, **served, dataset=name)
    pairs = side._config.data.dataset_type == PAIRED_ROUTE
    plan, asked = SeedPlan.from_settings(config), config.data.mixed.simulated_input
    pixel = simulated_pixel(config.data.scanner_twin)
    loader = MixedLoader(
        train, real, config.data.mixed.real_share, plan, coils=not pairs, ras_images=pairs,
        simulated_input=None
        if asked is None
        else SimulatedInput.of(asked, pixel, plan, side.served_records["train"]),
    )  # fmt: skip
    stamp = {
        **loader.stamp(),
        "split_hashes": hashes,
        "input_scale": {
            SIMULATED: scale_record(config.data),
            REAL: scale_record(side._config.data),
        },
        "phase_encode_axis": {
            SIMULATED: config.data.scanner_twin.phase_encode_axis,
            REAL: declared_line_axis(side._config.data),
        },
        "real": {"dataset_type": side._config.data.dataset_type, **side.split_provenance.to_json()},
    }
    stamp["validate_real"] = config.data.mixed.validate_real
    director.split_provenance = replace(director.split_provenance, mixed=stamp)
    director.worker_decisions["train_real"] = side.worker_decisions.get("train")
    logger.info("[mixed] %s: %s", name, loader.stamp())
    return loader, val


def _mix_sessions(director: Any, config: Any, train: Any, val_batch_size: int | None) -> Any:
    """``train`` mixed with the measured sessions of ``data.mixed.real_sessions`` or the files of
    ``data.mixed.session_files``."""
    from spectramr.data.builders.real_sessions import (
        real_session_loader,
        session_validation_loader,
    )
    from spectramr.data.builders.session_files import session_file_loader
    from spectramr.data.plane.mixed_loader import REAL, SIMULATED, MixedLoader
    from spectramr.data.plane_spec.scanner_twin_scale import scale_record
    from spectramr.data.splits.split_guard import guard_loader_split

    plan, files = SeedPlan.from_settings(config), config.data.mixed.session_files is not None
    if files:
        real, side_stamp = session_file_loader(config.data, train)
    else:
        real, side_stamp = real_session_loader(config.data, train, plan)
    served = {name: list(director.served_records[name]) for name in ("train", "val")}
    served["train"] += cast("RealSessionDataset", real.dataset).split_records()
    if config.data.mixed.validate_real:
        batch_size = val_batch_size or config.data.loader.batch_size
        director.real_val_loader = session_validation_loader(config.data, batch_size)
        held = cast("RealSessionDataset", director.real_val_loader.dataset)
        served["val"] += held.split_records()
    name = f"{config.data.dataset_type}+{'session_files' if files else 'real_sessions'}"
    hashes = guard_loader_split(SplitRole.TRAINING, **served, dataset=name)
    loader = MixedLoader(train, real, config.data.mixed.real_share, plan, coils=False)
    stamp = {
        **loader.stamp(),
        "split_hashes": hashes,
        "input_scale": {SIMULATED: scale_record(config.data), REAL: "one per session"},
        "phase_encode_axis": {
            SIMULATED: config.data.scanner_twin.phase_encode_axis,
            REAL: side_stamp["line_axes"] if files else -1,
        },
        "real": side_stamp,
        "validate_real": config.data.mixed.validate_real,
    }
    director.split_provenance = replace(director.split_provenance, mixed=stamp)
    logger.info("[mixed] %s: %s", name, loader.stamp())
    return loader


def kind_settings(config: Any, kind: str) -> Any:
    """The run's settings for the second side of ``item_mix``: items of ``kind``, unscheduled."""
    twin = config.data.scanner_twin
    update = {"item": kind, "item_mix": None, "neighbor_slices": None, "drawn_side": True}
    data = config.data.model_copy(update={"scanner_twin": twin.model_copy(update=update)})
    return config.model_copy(update={"data": data})


def build_kind_mixed_dataloaders(director: Any, **primary: Any) -> tuple[Any, Any]:
    """``(KindMixedLoader, validation loader)``. ``primary``: arguments of ``build_dataloaders``.

    The run's own kind is built as without the mix, so validation, the condition controller and the
    held-out test pass are its own. The other kind is built by a director of its own, for its
    training items only, which are scans of the same training patients.
    """
    from spectramr.data.plane.mixed_loader import KindMixedLoader

    config = director._config
    ((kind, share),) = config.data.scanner_twin.item_mix.items()
    train, val = director.build_dataloaders(split_role=SplitRole.TRAINING, **primary)
    side = _side_director(director, kind_settings(config, kind))
    other, _ = side.build_dataloaders(split_role=SplitRole.TRAINING, train_only=True)
    loader = KindMixedLoader(train, other, share, SeedPlan.from_settings(config))
    stamp = loader.stamp()
    director.split_provenance = replace(director.split_provenance, mixed=stamp)
    director.worker_decisions["train_item_mix"] = side.worker_decisions.get("train")
    logger.info("[item_mix] %s", stamp)
    return loader, val
