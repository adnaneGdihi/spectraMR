"""One episode of scanning: what the environments keep of ``B`` patients. SIMULATED data."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM, acquisition_row
from spectramr.infrastructure.physics.fft_ops import ifft2c

__all__ = ["Episode", "Patient", "batch_of", "per_patient", "protocol_row"]

Patient = tuple  # (split, patient class, index), and with several visits also the visit

_PER_PATIENT = ("TR_ms", "TE_ms", "FA_deg", "b_s_per_mm2", "TI_ms")


@dataclass
class Episode:
    """``B`` patients. ``kspace`` is the sum of the averages ``[B, M, coils, H, W]``."""

    patients: list[Patient]
    presets: list[str]
    chosen: list[bool]  #: whether the scanner is fixed; the first action fixes it otherwise
    kspace: torch.Tensor
    mask: torch.Tensor  #: [B, M, H, W]
    coils: torch.Tensor  #: [B, coils, H, W]
    noise: torch.Tensor  #: [B, M] noise per k-space sample of one average
    averages: torch.Tensor  #: [B, M]
    used: list[float]
    takes: list[list[int]]
    done: list[bool]
    minutes: list[float]  #: latest contrast-agent time taken, -1: none
    slots: list[list[tuple]] = field(default_factory=list)  #: free settings only
    row_takes: list[list[int]] = field(default_factory=list)
    slot_seconds: list[list[float]] = field(default_factory=list)
    thrown: list[dict[tuple, int]] = field(default_factory=list)  #: slot key to scans discarded
    notes: torch.Tensor = field(default_factory=lambda: torch.zeros(0))  #: [B, M, note] faults
    last: list[Any] = field(default_factory=list)  #: what ``scan_redo`` takes back
    redone: list[int] = field(default_factory=list)

    @classmethod
    def empty(
        cls, patients: list[Patient], presets: list[str], chosen: list[bool], *,
        contrasts: int, rows: int, coils: int, n: int, device: torch.device, note: int = 0,
    ) -> Episode:  # fmt: skip
        """Nothing scanned: ``contrasts`` slots of k-space, ``rows`` counters."""
        b = len(patients)
        return cls(
            patients=list(patients),
            presets=presets,
            chosen=chosen,
            kspace=torch.zeros((b, contrasts, coils, n, n), dtype=torch.complex64, device=device),
            mask=torch.zeros((b, contrasts, n, n), device=device),
            coils=torch.zeros((b, coils, n, n), dtype=torch.complex64, device=device),
            noise=torch.zeros((b, contrasts), device=device),
            averages=torch.zeros((b, contrasts), device=device),
            used=[0.0] * b,
            takes=[[0] * rows for _ in range(b)],
            done=[False] * b,
            minutes=[-1.0] * b,
            notes=torch.zeros((b, contrasts, note), device=device),
            last=[None] * b,
            redone=[0] * b,
        )


def batch_of(
    episode: Episode,
    k: int,
    vectors_of: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor],
    table_of: Callable[[torch.Tensor], list[dict[str, Any]]],
) -> dict[str, Any]:
    """The batch keys of a session from the first ``k`` contrasts of ``episode``. Absent ones are
    zeros; the scale is that of the acquired images. ``vectors_of(patient, noise [k], scale)`` is
    one patient's ``acquisition_vector``, ``table_of(averages had [B, k])`` the rows."""
    count = episode.averages[:, :k].clamp_min(1.0)
    kspace = episode.kspace[:, :k] / count[:, :, None, None, None]
    images = (episode.coils[:, None].conj() * ifft2c(kspace)).sum(2).abs()
    scale = (HEADROOM * images.amax((1, 2, 3))).clamp_min(1e-12)
    noise = episode.noise[:, :k] / count.sqrt()
    vectors = [vectors_of(i, noise[i], scale[i]) for i in range(len(episode.presets))]
    return {
        "observed_contrasts": images / scale[:, None, None, None],
        "contrast_kspace": kspace / scale[:, None, None, None, None],
        "contrast_mask": episode.mask[:, :k],
        "sensitivity_complex": episode.coils,
        "acquisition_vector": torch.stack(vectors),
        "acquisition_params": table_of(count),
        "present": (episode.averages[:, :k] > 0).float(),
        "scale": scale,
    }


def protocol_row(protocol: Any, timing: Any, b_value: float, batch: int) -> dict[str, Any]:
    """An ``acquisition_params`` row: that of a stored session, its numbers one a patient."""
    return per_patient(acquisition_row(protocol, timing, b_value), batch)


def per_patient(row: dict[str, Any], batch: int) -> dict[str, Any]:
    return {k: torch.full((batch,), v) if k in _PER_PATIENT else v for k, v in row.items()}
