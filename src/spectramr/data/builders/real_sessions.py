"""The measured side of ``data.mixed.real_sessions``: its people, its loader and its records."""

from __future__ import annotations

from typing import Any

from spectramr.core.seeding import SeedPlan
from spectramr.data.index.real_sessions import session_from_file, sessions_from_manifest
from spectramr.data.plane.datasets.real_sessions import RealSessionDataset, file_records
from spectramr.data.plane.director_build import plane_collate
from spectramr.data.plane.loader import SubjectsLoader
from spectramr.data.splits.split_guard import assert_disjoint_subjects

__all__ = [
    "held_loader",
    "loader_beside",
    "real_session_loader",
    "session_file_dataset",
    "session_test_loader",
    "session_validation_loader",
]


def real_session_loader(
    data: Any, simulated: Any, plan: SeedPlan
) -> tuple[SubjectsLoader, dict[str, Any]]:
    """``(loader, stamp)``: shuffled whole batches of the manifest's people, collated and ordered
    as ``simulated``'s. ``data`` is the run's data block."""
    config = data.mixed.real_sessions
    names = [c.contrast for c in config.contrasts]
    people = sessions_from_manifest(config.manifest, names)
    dataset = RealSessionDataset(people, config, plan)
    loader = loader_beside(simulated, dataset, data.loader.batch_size, config.num_workers)
    stamp = {
        "manifest": config.manifest,
        "registration": config.registration,
        "coil_maps": f"{config.coil_maps_root} ({config.coil_maps_recipe})",
        "lines": [config.line_pattern, config.acceleration, config.center_fraction],
        **dataset.provenance(),
    }
    return loader, stamp


def loader_beside(
    simulated: Any, dataset: Any, batch_size: int, num_workers: int
) -> SubjectsLoader:
    """Shuffled whole batches of ``dataset``, collated and ordered as ``simulated``'s."""
    loader = SubjectsLoader(
        dataset,
        collate_fn=simulated.collate_fn,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=simulated.pin_memory,
        drop_last=True,
    )
    loader.draw_role = simulated.draw_role
    return loader


def recorded_people(config: Any, session_files: list[str]) -> RealSessionDataset:
    """The people of ``session_files``, else of the reader block's manifest."""
    names = [c.contrast for c in config.contrasts]
    if session_files:
        people = [session_from_file(p, names) for p in session_files]
    else:
        people = sessions_from_manifest(config.manifest, names)
    return RealSessionDataset(people, config)


def session_test_loader(data: Any, batch_size: int) -> SubjectsLoader:
    """``data.mixed.real_sessions.test_sessions`` in order. A person or file of the training or
    validation manifest is refused."""
    config = data.mixed.real_sessions
    dataset = session_file_dataset(data, config.test_sessions)
    names = [c.contrast for c in config.contrasts]
    splits = {"train": file_records(sessions_from_manifest(config.manifest, names))}
    if config.validation_manifest is not None:
        splits["val"] = file_records(sessions_from_manifest(config.validation_manifest, names))
    splits["test"] = dataset.split_records()
    assert_disjoint_subjects(splits, dataset="real_sessions")
    return held_loader(data, dataset, batch_size)


def session_validation_loader(data: Any, batch_size: int) -> SubjectsLoader:
    """``data.mixed.real_sessions.validation_manifest`` in order."""
    config = data.mixed.real_sessions
    names = [c.contrast for c in config.contrasts]
    people = sessions_from_manifest(config.validation_manifest, names)
    return held_loader(data, RealSessionDataset(people, config), batch_size)


def held_loader(data: Any, dataset: Any, batch_size: int) -> SubjectsLoader:
    """``dataset`` in order, collated as a validation batch."""
    return SubjectsLoader(
        dataset, collate_fn=plane_collate(data, "val", None), batch_size=batch_size
    )


def session_file_dataset(data: Any, paths: list[str]) -> RealSessionDataset:
    """The sessions of the session files ``paths``, in that order, for a held-out pass."""
    config = data.mixed.real_sessions
    names = [c.contrast for c in config.contrasts]
    people = [session_from_file(p, names) for p in paths]
    return RealSessionDataset(people, config)
