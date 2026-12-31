"""A small scan folder as a low-field console writes one, with the raw data in a shuffled order."""

from __future__ import annotations

import json
import re

import numpy as np
import torch
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_encoding import encode
from spectramr_io.sequence_library import write_sequence
from spectramr_io.testing import ismrmrd

LARMOR_HZ = 2.0e6
FIELD_T = LARMOR_HZ / 42.57747892e6
N, FOV_MM = 8, 200.0


def sequence_text(train=1):
    if train == 1:
        kind, extra = "spin_echo", {"te_ms": 20.0, "lines": range(N)}
    else:
        kind, extra = "fast_spin_echo", {"te_ms": 20.0, "echo_train": train, "echo_spacing_ms": 10}
    return write_sequence(
        kind, matrix=(N, N), fov_mm=(FOV_MM, FOV_MM), slice_mm=5.0, tr_ms=3000.0, dwell_us=50.0,
        dummies=0, **extra,
    )  # fmt: skip


def play_disc(text, maps):
    scanner = ScannerCondition(maps.field_t, 1, coil_seed=None)
    out = play(encode(text).sequence, maps, scanner, matrix=(N, N), noise_seed=None)
    return out.signal.numpy().reshape(1, -1, N)


def write_folder(folder, signal, text, *, larmor=LARMOR_HZ, stated_t=FIELD_T, order=None):
    """``signal`` is ``(coil, readout, sample)`` in play order, stored in ``order``."""
    folder.mkdir(parents=True, exist_ok=True)
    coils, readouts, samples = signal.shape
    k = encode(text).k.reshape(readouts, samples, 3).astype(np.float32)
    rows = [((), 0, 0)] * readouts
    heads, _, _ = ismrmrd.acquisitions(rows, ns=samples, nc=coils, channels=range(coils), td=3)
    heads["available_channels"], heads["sample_time_us"] = coils, 50.0
    heads["idx"]["slice"] = 0
    order = range(readouts) if order is None else order
    size = f"<x>{N}</x><y>{N}</y><z>1</z>"
    fov = f"<x>{FOV_MM}</x><y>{FOV_MM}</y><z>5</z>"
    xml = re.sub(r"<matrixSize>.*?</matrixSize>", f"<matrixSize>{size}</matrixSize>", ismrmrd.XML)
    xml = re.sub(r"(<fieldOfView_mm>).*?(</fieldOfView_mm>)", rf"\g<1>{fov}\g<2>", xml)
    xml = xml.replace("_T>3.0<", f"_T>{stated_t}<")
    ismrmrd.write(
        folder / "data.mrd", heads[list(order)],
        [signal[:, i].astype(np.complex64) for i in order], [k[i] for i in order], xml=xml,
    )  # fmt: skip
    (folder / "sequence.seq").write_text(text)
    meta = {"acquisition_parameter": {"larmor_frequency": larmor}, "info": {"note": "phantom"}}
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder


def numbered(readouts=N):
    """A signal whose every sample is its own play index."""
    return torch.arange(1.0, readouts * N + 1).reshape(1, readouts, N).to(torch.complex64).numpy()
