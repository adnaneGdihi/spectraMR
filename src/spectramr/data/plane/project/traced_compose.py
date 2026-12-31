"""``TracedCompose`` on the plane.

Outside a snapshot step it is the plane ``Compose``: the members run as one native chain. The
precision gate and the recording helpers are ``stage_common.traced_members``, shared with the
owner; the member loop of a snapshot step is the owner's, over plane images (the owner's
``subject_tensors`` tests for its backend's ``Image``). Casts and records only replace image data,
so the call keeps the copy-on-write copy. Equivalence: the members' (bitwise for bitwise members), records
included. Peak memory: the chain's; on a snapshot step one clone of every subject tensor
per member, held until the snapshot writer settles the trace, as the owner's.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core import snapshot_trace
from spectramr.data import chain_precision
from spectramr.data.plane.compose import Compose, call_owned
from spectramr.data.plane.image_names import record_names
from spectramr.data.plane.project.volume_step import VolumeStep
from spectramr.data.plane.subject import Subject
from spectramr.data.stage_common.traced_members import (
    precision_bounded_apply,
    record_members,
)


def subject_tensors(subject: Any) -> dict[str, torch.Tensor]:
    """Every image and tensor a subject carries, by key (the owner's, for plane images)."""
    out: dict[str, torch.Tensor] = {}
    for key, value in subject.items():
        if chain_precision._is_image(value):
            out[key] = value.data
        elif isinstance(value, torch.Tensor):
            out[key] = value
    return out


class TracedCompose(Compose):
    precision_boundary = False

    def apply_transform(self, subject: Subject) -> Subject:
        if any(isinstance(t, VolumeStep) for t in self.transforms):
            record_names(subject)
        return precision_bounded_apply(self, subject)

    _plane_native_apply = apply_transform

    def _apply_members(self, subject: Subject) -> Subject:
        if not snapshot_trace.is_active():
            return call_owned(Compose(self.transforms), subject)
        return record_members(subject, self.transforms, call_owned, subject_tensors)
