"""Private helpers of :mod:`spectramr.pipelines.make`: settings and split resolution, loader order."""

from pathlib import Path
from typing import Any

from spectramr.config.settings import TrainingSettings
from spectramr.data.index.paired_partition import declares_twin_heldout


def _resolve_settings(
    config_path: Path | None, config: TrainingSettings | None
) -> TrainingSettings:
    """Resolve a :class:`TrainingSettings` from an in-memory object or a path.

    An explicit in-memory ``config`` wins; otherwise the YAML at
    ``config_path`` is loaded via the SSOT :meth:`TrainingSettings.from_yaml`.
    Passing neither raises (no silent default — pitfall #9): the scripting-API
    in-memory path and the YAML path are the only two sources.

    Args:
        config_path: Path to a training-config YAML, or ``None``.
        config: An already-built in-memory ``TrainingSettings``, or ``None``.

    Returns:
        The resolved frozen ``TrainingSettings``.
    """
    if config is not None:
        return config
    if config_path is None:
        raise ValueError("make_*: provide either config_path or config")
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    return TrainingSettings.from_yaml(str(config_path))


def _config_path_label(config_path: Path | None) -> str:
    """Provenance label for the config source (path or ``<in-memory>``)."""
    return str(config_path) if config_path else "<in-memory>"


#: Split name -> the loader the director actually produces for it.
#:
#: The director yields exactly ``(train_loader, val_loader)``; the held-out test loader of an
#: arm that declares ``data.source.test_index_path`` is built by the training environment and
#: scored by ``pipelines/test_pass.py``, not through here. So ``test`` resolves to the
#: VALIDATION loader, and the metadata says so via ``split_resolved`` rather than letting a
#: test-set number pass as something it is not.
_SPLIT_TO_LOADER: dict[str, str] = {
    "train": "train",
    "val": "val",
    "validation": "val",
    "test": "val",
}


def _refuse_substitution_for_a_declared_test_set(config: TrainingSettings, split: str) -> None:
    """A config that declares a held-out test set must not get validation as ``test``.

    The ``test -> val`` mapping below is honest only while no test set exists:
    the metadata says ``split_resolved: val`` and nobody can mistake the number.
    Once ``data.source.test_index_path`` (or ``data.enable_test_split``) is
    declared, the same substitution would report a checkpoint-selection number
    as a held-out one -- so it raises until the pipeline builds the test loader.
    """
    if split != "test":
        return
    data = config.data
    source = getattr(data, "source", None)
    declared = (
        bool(getattr(source, "test_index_path", None))
        or bool(getattr(data, "enable_test_split", False))
        or declares_twin_heldout(data)
    )
    if declared:
        raise RuntimeError(
            "This config declares a held-out test set (data.source.test_index_path / "
            "data.enable_test_split), but the data pipeline builds no test loader yet. "
            "Refusing to hand back the VALIDATION loader as 'test': that would report a "
            "checkpoint-selection number as a held-out one. Ask for split='val' "
            "explicitly, or build the test loader first."
        )


def _resolve_split(split: str) -> str:
    """Map a requested split to the director's loader key, or RAISE.

    One owner for the mapping (non-negotiable 17). Both ``make_dataset`` and
    ``make_dataloader`` used to carry their own ``if/elif`` whose ``else`` was the
    TRAIN loader, so an unrecognised split silently returned training data while
    the returned metadata echoed the bogus name back -- an artifact that looks
    authoritative while reporting the wrong split (non-negotiable 3). Two copies
    of the chain is how the same bug got written twice.
    """
    try:
        return _SPLIT_TO_LOADER[split]
    except KeyError:
        raise ValueError(
            f"Unknown split {split!r}. Choose one of {sorted(_SPLIT_TO_LOADER)}. "
            "Note 'test' currently resolves to the validation loader -- the "
            "pipeline builds no held-out test set yet (issue #665); the returned "
            "metadata records that under 'split_resolved'."
        ) from None


def _loader_shuffles(dataloader: Any) -> bool | None:
    """Whether ``dataloader`` actually randomises order, or ``None`` if unknown.

    Read off the CONSTRUCTED loader, replacing a ``split == "train"`` guess.

    **The queue must be checked first.** On the TorchIO path the loader's sampler
    is a ``SequentialSampler`` *by design* -- ``tio.Queue`` requires it, because
    the Queue is what randomises (``shuffle_subjects`` / ``shuffle_patches``,
    both defaulting True for train). Asking the sampler alone therefore reports
    ``False`` for a training loader that does shuffle: a new wrong answer in
    place of the old one, and a more convincing one for being "measured".

    ``None`` is a legitimate result. An order this cannot characterise is
    reported as unknown rather than guessed (non-negotiable 3).
    """
    dataset = getattr(dataloader, "dataset", None)
    q_subjects = getattr(dataset, "shuffle_subjects", None)
    q_patches = getattr(dataset, "shuffle_patches", None)
    if isinstance(q_subjects, bool) or isinstance(q_patches, bool):
        return bool(q_subjects) or bool(q_patches)

    sampler = getattr(dataloader, "sampler", None)
    if sampler is not None:
        from torch.utils.data import RandomSampler, SequentialSampler
        from torch.utils.data.distributed import DistributedSampler

        if isinstance(sampler, RandomSampler):
            return True
        if isinstance(sampler, SequentialSampler):
            return False
        if isinstance(sampler, DistributedSampler):
            return bool(sampler.shuffle)

    shuffle_attr = getattr(dataloader, "shuffle", None)
    return bool(shuffle_attr) if isinstance(shuffle_attr, bool) else None
