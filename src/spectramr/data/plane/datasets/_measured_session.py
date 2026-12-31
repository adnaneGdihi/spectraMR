"""The item of one slice of a multi-contrast session read from files, for its two readers:
``real_sessions`` and ``session_files``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import torch

from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM

__all__ = ["measured_session_item"]


def measured_session_item(
    *,
    observed: torch.Tensor,
    reference: torch.Tensor,
    kspace: torch.Tensor,
    masks: torch.Tensor,
    maps: torch.Tensor,
    rows: list[dict[str, Any]],
    vectors: torch.Tensor,
    has_reference: bool,
    subject: str,
    file_id: str,
    plane: int,
    sources: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The keys a simulated session has, in one scale for every contrast: they share one receiver
    gain. The first axis of the tensors is the contrast, except for ``maps``. The noise column of
    ``vectors`` is given in the k-space's units. ``sources``: where each setting came from; None for
    a session that was simulated, whose gain between contrasts is known."""
    scale = HEADROOM * observed.amax()
    observed, reference, vectors = observed / scale, reference / scale, vectors.clone()
    vectors[:, 10] /= scale
    measured = sources is not None
    return {
        "input": observed,
        "observed_contrasts": observed,
        "target": reference,
        "reference_contrasts": reference,
        "contrast_kspace": kspace / scale,
        "contrast_mask": masks,
        "sensitivity_complex": maps,
        "acquisition_params": rows,
        "acquisition_vector": vectors,
        "scale": scale.reshape(()),
        **({"free_contrast_gain": torch.tensor(True)} if measured else {}),
        "has_reference_contrasts": torch.tensor(has_reference),
        "subject_id": subject,
        "file_id": file_id,
        "slice_index": torch.tensor(plane),
        **({"value_sources": json.dumps(sources)} if measured else {}),
    }
