"""What a scanner streamed to ``spectramr serve``, kept as session files for later training."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.data.scanner_twin_lines import COLUMNS, ROWS
from spectramr.data.ismrmrd_header import read_ismrmrd_header
from spectramr.data.live_exchange import volume_kspace, volume_members
from spectramr.data.session_file import ContrastScan, SessionRecord, write_session_file

logger = logging.getLogger(__name__)

__all__ = ["IncomingSessions"]

#: Session value to the header field that states it.
_HEADER = {
    "TR_ms": "TR", "TE_ms": "TE", "TI_ms": "TI", "field_t": "system_field_strength_T",
    "echo_train": "echo_train_length", "header_flip_deg": "flip_angle_deg",
}  # fmt: skip
#: Position of the echo ("contrast") in a grid's counters.
_ECHO = 1


class IncomingSessions:
    """Writes each volume of a session to ``folder`` as one session file of the contrast ``contrast``,
    in the orientation (``axis``) and readout (``oversampling``) the served arm sees.

    Only what the header states is written. Neither the patient nor the scan is named: every volume
    gets a subject of its own, so two scans of one person are two subjects.
    """

    def __init__(self, folder: Path, contrast: str, axis: str, oversampling: str | None) -> None:
        self.folder, self.contrast = Path(folder), contrast
        self.axis, self.oversampling = axis, oversampling

    def save(self, header_xml: str, grids: Sequence[Any]) -> list[Path]:
        fields = read_ismrmrd_header(header_xml)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        paths = []
        for members in volume_members(grids):
            subject = f"incoming-{stamp}-{uuid.uuid4().hex[:8]}"
            record = self._record(subject, fields, [grids[i] for i in members])
            paths.append(write_session_file(self.folder / f"{subject}.h5", record))
        logger.info("%d volume(s) of the session kept in %s", len(paths), self.folder)
        return paths

    def _record(self, subject: str, fields: dict[str, Any], grids: list[Any]) -> SessionRecord:
        kspace = torch.from_numpy(volume_kspace(grids, self.axis, self.oversampling))
        lines = np.stack([g.sampled.any(axis=1) for g in grids])
        first = self.axis == "first"
        mask = torch.from_numpy(lines)[(slice(None), None) if first else (..., None)]
        mask = mask.expand(-1, *kspace.shape[-2:])
        voxel = _voxel_mm(fields)
        if first and voxel is not None:
            voxel = (voxel[1], voxel[0], voxel[2])
        stated = {
            key: value
            for key, name in _HEADER.items()
            if (value := _stated(fields.get(name), grids[0].counters[_ECHO])) is not None
            and (value > 0 or key == "TI_ms")  # a header writes 0 for what it does not say
        }
        stated["phase_encode_axis"] = COLUMNS if first else ROWS
        if voxel is not None:
            stated["voxel_mm"] = list(voxel)
        return SessionRecord(
            subject_id=subject,
            origin="measured",
            contrasts={self.contrast: ContrastScan(stated, kspace=kspace, mask=mask)},
            coil_maps_policy="estimate",
        )


def _stated(value: Any, echo: int) -> float | None:
    """One number of a header field; of several (one an echo) that of ``echo``, None past the last."""
    if isinstance(value, list | tuple):
        value = (
            None if not value else value[0] if len(value) == 1 else dict(enumerate(value)).get(echo)
        )
    return None if value is None else float(value)


def _voxel_mm(fields: dict[str, Any]) -> tuple[float, float, float] | None:
    """(phase, readout, slice) of the encoded voxel; None when the header lacks a part of it."""
    fov, matrix = fields.get("encoded_fov_mm"), fields.get("encoded_matrix")
    if not fov or not matrix:
        return None
    return (fov[1] / matrix[1], fov[0] / matrix[0], fields.get("slice_thickness_mm") or fov[2])
