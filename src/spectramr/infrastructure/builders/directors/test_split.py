"""The held-out test loader: the validation pipeline pointed at ``data.source.test_index_path``.

A test pass must see the data exactly as validation does (same transforms, target mode and
scoring maps) over different subjects, so the loader is the validation loader of a config
whose validation manifest is the test manifest rather than a second dataset path.
"""

from __future__ import annotations

from typing import Any

from torch.utils.data import DataLoader

from spectramr.config.schemas.enums import SplitRole
from spectramr.data.index.manifest_v1 import ManifestRefusedError, read_v1
from spectramr.data.index.paired_partition import declares_test_set_in, declares_twin_heldout
from spectramr.data.splits.split_guard import assert_disjoint_subjects

#: A held-out or inference pass is never capped.
UNCAPPED_LOADER = {"num_batches": None, "num_samples": None}
#: One slice per batch, so every metric row is a single slice rather than a batch mean.
TEST_BATCH_SIZE = 1


def declares_test_set(config: Any) -> bool:
    """Whether the arm names a held-out test set: a test manifest or a config-owned paired test."""
    return declares_test_set_in(getattr(config, "data", None))


def config_for_test_split(config: Any) -> Any:
    """A copy of ``config`` whose validation split IS the test set, uncapped.

    ``validation.loader.num_batches`` / ``num_samples`` cap a validation pass for speed; a
    reported test number covers every record, so both are cleared. The director always builds a
    training half too; it is pointed at the same small manifest so the pass does not index the
    full training corpus.

    A test set the partition carves (a paired test fraction, a manifest's ``split_hint`` test
    side) is pinned by its subjects (:func:`_config_for_partition_test`).

    Raises:
        ValueError: The arm declares no held-out test set.
    """
    if not declares_test_set(config):
        raise ValueError(
            "No held-out test set: declare data.source.test_index_path, or data.enable_test_split "
            "on a partition that carves one. Refusing to build a 'test' loader from the "
            "validation or training manifest."
        )
    if declares_twin_heldout(config.data):
        return _config_for_held_out_patients(config)
    source = config.data.source
    if not source.test_index_path:
        return _config_for_partition_test(config)
    return _config_validating_on(config, source.test_index_path)


def config_for_calibration_split(config: Any) -> Any:
    """A copy of ``config`` whose validation split IS the residual calibration manifest, uncapped.

    Built exactly as the test split is, so calibration sees the data as validation does.

    Raises:
        ValueError: The arm declares no ``data.source.calibration_index_path``.
    """
    path = getattr(getattr(getattr(config, "data", None), "source", None), "calibration_index_path", None)
    if not isinstance(path, str) or not path:
        raise ValueError(
            "No residual calibration set: declare data.source.calibration_index_path, a manifest "
            "disjoint from the train, validation and test manifests."
        )
    return _config_validating_on(config, path)


#: The calibration loader is built under this role: its train half is the served manifest.
CALIBRATION_SPLIT_ROLE: SplitRole = SplitRole.EVALUATION

#: ``data.source`` manifests the calibration manifest must be disjoint from, with their split names.
DISJOINT_FROM: tuple[tuple[str, str], ...] = (
    ("index_path", "train"),
    ("validation_index_path", "validation"),
    ("test_index_path", "test"),
)


def _declared_records(source: Any, key: str, split: str) -> list[dict[str, Any]] | None:
    path = getattr(source, key, None)
    if not isinstance(path, str) or not path:
        return None
    try:
        return read_v1(path, knob=f"data.source.{key}").records
    except ManifestRefusedError as exc:
        raise ValueError(
            f"calibration split disjointness cannot be verified: the {split} manifest is not "
            f"readable on this host: {exc}"
        ) from exc


def assert_calibration_split_verified(settings: Any) -> None:
    """Raise unless the calibration manifest is verified disjoint from every declared manifest.

    Reads the calibration manifest and the train/validation/test manifests that are declared and
    compares all of them at once (U3). Host-side, once per run.

    Raises:
        SplitLeakError: Two of the manifests share a subject.
        ValueError: The split cannot be verified (no calibration manifest, a declared manifest
            unreadable on this host, or nothing else declared to compare against); never skipped.
    """
    source = getattr(getattr(settings, "data", None), "source", None)
    if not isinstance(getattr(source, "calibration_index_path", None), str) or not source.calibration_index_path:
        raise ValueError(
            "calibration split disjointness cannot be verified: no data.source.calibration_index_path declared."
        )
    splits = {}
    for key, split in DISJOINT_FROM:
        records = _declared_records(source, key, split)
        if records is not None:
            splits[split] = records
    if not splits:
        raise ValueError(
            "calibration split disjointness cannot be verified: no train/validation/test manifest "
            "declared to compare against."
        )
    splits["calibration"] = _declared_records(source, "calibration_index_path", "calibration")
    assert_disjoint_subjects(splits, dataset=str(settings.data.dataset_type))


def verified_calibration_split(settings: Any) -> Any:
    """``config_for_calibration_split(settings)`` once ``assert_calibration_split_verified`` passed."""
    assert_calibration_split_verified(settings)
    return config_for_calibration_split(settings)


def _config_validating_on(config: Any, index_path: str) -> Any:
    """``config`` with ``index_path`` as both manifests, no test or calibration set, uncapped.

    The training half points at the same small manifest so the pass does not index the corpus.
    """
    source = config.data.source.model_copy(
        update={
            "index_path": index_path,
            "validation_index_path": index_path,
            "test_index_path": None,
            "calibration_index_path": None,
        }
    )
    update: dict[str, Any] = {"data": config.data.model_copy(update={"source": source})}
    validation = getattr(config, "validation", None)
    if validation is not None:
        loader = validation.loader.model_copy(update=UNCAPPED_LOADER)
        update["validation"] = validation.model_copy(update={"loader": loader})
    return config.model_copy(update=update)


def _config_for_held_out_patients(config: Any) -> Any:
    """A copy whose validation split serves the scanner twin's held-out patients, uncapped."""
    twin = config.data.scanner_twin.model_copy(update={"held_out_as_validation": True})
    update: dict[str, Any] = {"data": config.data.model_copy(update={"scanner_twin": twin})}
    validation = getattr(config, "validation", None)
    if validation is not None:
        loader = validation.loader.model_copy(update=UNCAPPED_LOADER)
        update["validation"] = validation.model_copy(update={"loader": loader})
    return config.model_copy(update=update)


def _config_for_partition_test(config: Any) -> Any:
    """The partition's test subjects, pinned, become the validation subjects of a copy.

    The ids come from the same partition that trained the arm, so the test loader cannot
    re-carve a different test set. Training is capped to one record: the director builds a
    training half too, and it must not index the corpus for a pass that never trains.
    """
    from spectramr.data.index.manifest_loader import ManifestLoader
    from spectramr.infrastructure.builders.directors.build_prepare import partition_seed

    data = config.data
    test_ids = ManifestLoader.load_index(data, partition_seed(config)).partition.subjects["test"]
    if not test_ids:
        raise ValueError("The declared paired test partition resolved to no subjects.")
    split = data.split.model_copy(
        update={
            "type": "subjects",
            "val_subjects": test_ids,
            "test_subjects": None,
            "max_train_subjects": 1,
            "max_val_subjects": None,
        }
    )
    data = data.model_copy(update={"split": split, "enable_test_split": False})
    update: dict[str, Any] = {"data": data}
    validation = getattr(config, "validation", None)
    if validation is not None:
        loader = validation.loader.model_copy(update=UNCAPPED_LOADER)
        update["validation"] = validation.model_copy(update={"loader": loader})
    return config.model_copy(update=update)


def measured_test_sessions(config: Any) -> list[str]:
    """The session files the held-out pass reads instead of the simulated people; empty: none."""
    mixed = getattr(getattr(config, "data", None), "mixed", None)
    sessions = getattr(mixed, "real_sessions", None)
    return list(sessions.test_sessions) if sessions is not None else []


def build_test_loader(config: Any, device: Any = None, **loader_kwargs: Any) -> DataLoader:
    """The test loader for ``config``; ``loader_kwargs`` are ``build_dataloaders``' arguments.

    ``device`` is the run's resolved device, where its transform chain runs. The batch size is not
    an argument: the test loader always batches ``TEST_BATCH_SIZE``.
    """
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    if measured_test_sessions(config):
        from spectramr.data.builders.real_sessions import session_test_loader

        return session_test_loader(config.data, TEST_BATCH_SIZE)
    director = DataPipelineDirector(config_for_test_split(config), device)
    _, test_loader = director.build_dataloaders(
        **loader_kwargs,
        val_batch_size=TEST_BATCH_SIZE,
        split_role=SplitRole.EVALUATION,
        val_only=True,
    )
    return test_loader


__all__ = [
    "TEST_BATCH_SIZE",
    "build_test_loader",
    "config_for_calibration_split",
    "config_for_test_split",
    "declares_test_set",
    "measured_test_sessions",
]
