"""The one image that an item takes of a sequence that reads several (``protocols.*.image``). All data is
SIMULATED."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.data.scanner_twin_families import FAMILY_ROWS
from spectramr.data.plane.datasets._scanner_twin_library import part

__all__ = ["ImageEncoding", "image_of", "image_samples", "pathway_of"]

#: The two readouts whose sum has the slice of one whole pulse, by their label.
_SUMMED = {"ultrashort_echo": "SET"}


@dataclass(frozen=True)
class ImageEncoding:
    """An ``Encoding`` of the library with the samples of one image, and the timing of that image."""

    sequence: Any = field(repr=False)
    k: np.ndarray = field(repr=False)
    readout: np.ndarray = field(repr=False)
    te_ms: float
    tr_ms: float
    ti_ms: float
    flip_deg: float
    b_value: float
    echo_train: int
    readouts: int
    labels: dict[str, np.ndarray] = field(repr=False)
    #: ``(part, sample)``: where the samples lie in the play, whose parts are summed; None: all of them.
    samples: np.ndarray | None = field(repr=False)


def pathway_of(row: Any) -> tuple[int, ...] | None:
    """The coherence orders of the echo that the protocol ``row`` reads; None: that of the excitation."""
    if row.file is not None or row.family != "steam":
        return None
    knob = "protocols.*.family: steam"
    return part(knob, "sequence_diffusion", ("STEAM_ORDERS",)).STEAM_ORDERS


def _picked(row: Any, code: Any, chosen: np.ndarray, samples: np.ndarray | None) -> ImageEncoding:
    """``code`` with the readouts ``chosen`` (bool, per readout), the timing that of the one nearest the
    centre of k-space. TR is that of the protocol where it states one: a train of excitations has its own."""
    events = code.sequence.timeline()
    at = np.flatnonzero(chosen)
    nearest = [float(np.square(events[i].k).sum(1).min()) for i in at]
    central = events[at[int(np.argmin(np.asarray(nearest) > min(nearest) + 1e-6))]]
    sample = int(np.square(central.k).sum(1).argmin())
    times = part("protocols.*.image", "sequence_pathway", ("pulse_times",))
    excited = central.t_excitation_s
    turned = [t for t, use in times.pulse_times(code.sequence) if use == "i" and t < excited]
    kept = {f.name: getattr(code, f.name) for f in fields(ImageEncoding) if hasattr(code, f.name)}
    if samples is not None:
        kept["k"] = code.k[samples[0]]
        kept["readout"] = np.unique(code.readout[samples[0]], return_inverse=True)[1]
    return ImageEncoding(
        **kept | {
            "te_ms": 1e3 * float(central.sample_times_s[sample] - excited),
            "tr_ms": row.tr_ms or 1e3 * central.tr_s,
            "ti_ms": 1e3 * (excited - turned[-1]) if turned else 0.0,
            "flip_deg": central.flip_excitation_deg,
            "echo_train": int(np.bincount([events[i].repetition for i in at]).max()),
            "readouts": len(at),
        },
        samples=samples,
    )  # fmt: skip


def image_of(row: Any, code: Any) -> Any:
    """``code`` with the samples and the timing of the image that ``row`` serves."""
    known = None if row.file is not None else FAMILY_ROWS.get(row.family)
    if known is None:
        return code
    if label := _SUMMED.get(row.family):
        of = code.labels[label]
        pair = np.stack([np.flatnonzero(of[code.readout] == v) for v in (0, 1)])
        return _picked(row, code, of == 0, pair)
    if row.family == "steam":  # the library times the stimulated echo
        return code
    of = code.labels.get(known.label, np.zeros(code.readouts, int))
    if row.image > of.max():
        raise ValueError(f"image {row.image}: family {row.family} reads {of.max() + 1} here")
    chosen = of == row.image
    samples = np.flatnonzero(chosen[code.readout])[None] if of.any() else None
    return _picked(row, code, chosen, samples)


def image_samples(signal: torch.Tensor, code: Any) -> torch.Tensor:
    """The ``(coil, sample)`` signal of a play for the samples of ``code``."""
    if (samples := getattr(code, "samples", None)) is None:
        return signal
    return signal[:, torch.from_numpy(samples).to(signal.device)].sum(1)
