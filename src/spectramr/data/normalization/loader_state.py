"""What a collated batch says about whether the loader normalized its k-space."""

from __future__ import annotations

import enum
from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field


class LoaderNormalization(enum.Enum):
    """What a collated batch says about whether ``KSpaceNormalizationTransform`` ran.

    Only ``APPLIED`` puts the batch on the transform's output side. The other
    three are kept apart because each points at a different wiring fault.
    """

    APPLIED = "applied"
    MARKED_RAW = "marked_raw"
    NO_EVIDENCE = "no_evidence"
    IDENTITY_SCALE = "identity_scale"


# What each non-APPLIED verdict observed on the batch, and why it implicates the
# transform; the three point at different wiring faults, so they stay distinct.
UNNORMALIZED_EVIDENCE: dict[LoaderNormalization, tuple[str, str]] = {
    LoaderNormalization.MARKED_RAW: (
        "published kspace_normalized=False",
        "the dataset's own marker says the tensors left it raw, and "
        "KSpaceNormalizationTransform overwrites that marker with "
        "True whenever it runs — so it did not run on the tensor "
        "that reached the strategy",
    ),
    LoaderNormalization.NO_EVIDENCE: (
        "published NEITHER a kspace_scale NOR a 'kspace_normalized' marker",
        "the transform publishes both, so a batch carrying neither "
        "was not produced by a chain containing it",
    ),
    LoaderNormalization.IDENTITY_SCALE: (
        "published an IDENTITY kspace_scale (1.0) and no 'kspace_normalized' marker",
        "an identity scale is the placeholder a dataset publishes to say "
        "it served raw k-space; KSpaceNormalizationTransform overwrites "
        "it with the scale it divided by, so it did not run",
    ),
}


def loader_normalization(batch: Any, kspace_scale: Any) -> LoaderNormalization:
    """Classify ``batch`` by the evidence ``KSpaceNormalizationTransform`` leaves on it.

    Evidence, in order of authority:

    1. ``kspace_normalized`` -- True from the transform, False from a dataset
       that serves raw (``M4RawRepetitionDataset``). An explicit answer wins.
    2. Otherwise a non-identity ``kspace_scale``: something divided by it. An
       identity scale is the placeholder a raw-serving dataset publishes, so it
       proves nothing.

    Args:
        batch: A dict, :class:`~spectramr.data.batch_types.TrainingBatch` or
            ``None``; read through ``read_batch_field`` so ``.metadata`` is seen.
        kspace_scale: The batch's ``kspace_scale``, already read by the caller.

    Returns:
        The :class:`LoaderNormalization` verdict.
    """
    marker = read_batch_field(batch, "kspace_normalized")
    if marker is not None:
        # Collated markers arrive one per sample; `all` keeps a partially
        # normalized batch out of APPLIED and avoids `bool` on a multi-element tensor.
        if torch.is_tensor(marker):
            normalized = bool(marker.all())
        elif isinstance(marker, (list, tuple)):
            normalized = all(bool(m) for m in marker)
        else:
            normalized = bool(marker)
        return LoaderNormalization.APPLIED if normalized else LoaderNormalization.MARKED_RAW

    if kspace_scale is None:
        return LoaderNormalization.NO_EVIDENCE
    scale = (
        kspace_scale if torch.is_tensor(kspace_scale) else torch.as_tensor(kspace_scale)
    ).float()
    if not torch.allclose(scale, torch.ones_like(scale)):
        return LoaderNormalization.APPLIED
    return LoaderNormalization.IDENTITY_SCALE
