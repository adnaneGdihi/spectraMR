"""One 3-D scan of a slab: the library's closed form or its sequence engine, with the preset's errors,
the body's motion, noise and converter. All data is SIMULATED."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import torch

from spectramr.data.plane.datasets._scanner_twin_averages import once
from spectramr.data.plane.datasets._scanner_twin_body import moving_volume
from spectramr.data.plane.datasets._scanner_twin_carried import b0_direction
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition, input_scan
from spectramr.data.plane.datasets._scanner_twin_fat_lines import lines_of_slab
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_play import engine_options
from spectramr.data.plane.datasets._scanner_twin_receiver import (
    as_received,
    noise_level,
    receive,
)
from spectramr.data.plane.datasets._scanner_twin_slab import bands_of, finer, places_of, read_of
from spectramr.data.plane.datasets._scanner_twin_spin import with_physics

__all__ = ["IMAGING", "SlabScan", "ask_library", "scan_slab"]

#: ``volume.imaging`` to the library's module and function, and what each reads of the protocol.
IMAGING = {
    "closed_form": (
        "scanner_closed",
        "scan_volume",
        lambda _, row: {"ideal_spoiling": row.ideal_spoiling},
    ),
    "engine": ("scanner_volume", "play_volume", engine_options),
}


class SlabScan(NamedTuple):
    """``[coils, kz * ky, kx]``: ``measured`` with noise, errors and converter, of which only the
    acquired lines are those of the scan; ``reference`` without them. ``noise_std`` of a sample.
    The lines are in ``(kz, ky)`` order, not the order a sequence plays them in."""

    measured: torch.Tensor
    reference: torch.Tensor
    noise_std: float
    #: ``[1, kz, ky, 1]``, 1 where the sequence reads a line.
    read: torch.Tensor


def _geometry(slab: Any, n: int) -> dict[str, Any]:
    return {"matrix": (slab.partitions, n, n), "slab_mm": slab.partitions * slab.slice_mm}


def ask_library(
    slab: Any, n: int, seq: Any, layers: list[Any], scanner: Any, flow: Any, ideal_spoiling: bool
) -> None:
    """Raise what ``spectramr_io`` refuses of a scan of ``flow``: the closed form scans one line,
    which reaches every refusal; a sequence is checked without playing it."""
    if slab.imaging != "closed_form":
        checks = part("volume: flowing blood", "scanner_flow", ("check_flow",))
        return checks.check_flow(seq, layers, scanner, [flow], slab.slice_mm)
    closed = part("volume.imaging", "scanner_closed", ("scan_volume",))
    closed.scan_volume(
        seq, layers, scanner, noise_seed=None, lines=[0], flow=flow, ideal_spoiling=ideal_spoiling,
        **_geometry(slab, n),
    )  # fmt: skip


def _order(
    config: Any, anatomy: str, row: Any, code: Any, orders: dict[int, Any], device: Any, whole: bool
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """The sample of the play of ``code`` at each place of the k-space grid, -1 for none, and the lines
    ``[1, kz, ky, 1]`` that it reads; kept in ``orders``. ``whole``: ``code`` leaves nothing out."""
    if (order := orders.get(id(code))) is None:
        places = places_of(config, anatomy, row, code, whole)
        read = np.ones(places.shape[:2], np.float32) if whole else read_of(config, row, code, places)
        order = orders[id(code)] = (
            torch.from_numpy(places).flatten().to(device),
            torch.from_numpy(read)[None, ..., None].to(device),
        )
    return order


def scan_slab(
    config: Any, anatomy: str, protocol: Any, code: Any, fine: Any, layers: list[Any], condition: Condition,
    lines: list[int], noise_seed: int, orders: dict[int, Any], *,
    redraw: Callable[..., list[Any]], tissue: Callable[[Any], Any] | None = None,
) -> SlabScan:  # fmt: skip
    """``code``, the sequence of the row ``protocol``, on ``layers``; ``fine`` is that of the reference.
    Errors and motion follow the clock of the full scan; only the readouts of the ``(kz, ky)`` positions ``lines`` are sampled with them.
    ``orders`` keeps, per sequence, the sample that lies at each place of the k-space grid.
    ``redraw``: the moved phases of a grown lesion."""
    vol, n, seq = config.volume, config.matrix, code.sequence
    condition, wrong, receiver = input_scan(condition, seq, noise_seed)
    module, function, options = IMAGING[vol.imaging]
    image = finer(getattr(part("volume.imaging", module, (function,)), function), protocol)
    image = lines_of_slab(config, image)
    given = {
        **_geometry(vol, n), "offset_mm": condition.offset_mm, **options(config, protocol),
    }  # fmt: skip
    if condition.flow is not None:
        given["flow"] = condition.flow

    def imaged(played: Any, by: Any, **more: Any) -> Any:
        by, own = with_physics(given, played, layers, by)
        return image(played, layers, by, noise_seed=None, **own, **more)

    clean = once(condition.repeat, "clean", lambda: imaged(seq, condition.scanner))
    order, read = _order(config, anatomy, protocol, code, orders, clean.signal.device, False)
    # The readout that reads each (kz, ky): a train does not play them in grid order.
    played = (order[::n] // n).tolist()  # -1 where none does
    readouts = sorted({played[i] for i in lines} - {-1})
    body = moving_volume(
        config,
        anatomy,
        protocol,
        layers,
        noise_seed,
        redraw=redraw,
        repeat=condition.repeat,
        tissue=tissue,
        b0=b0_direction(condition.scanner),
    )
    signal = clean.signal.clone()
    if body is not None:
        seen = body(image, seq, wrong, lines=readouts, **given)
    elif wrong is not condition.scanner:
        seen = imaged(seq, wrong, lines=readouts)
    else:
        seen = None
    if seen is not None:
        rows = torch.as_tensor(readouts, device=signal.device)
        signal.zero_().view(signal.shape[0], -1, n)[:, rows] = seen.signal.view(
            signal.shape[0], len(readouts), n
        )
    std = float(clean.noise_std[0])
    noisy = part("item: volume", "scanner_closed", ("noisy",)).noisy
    signal = receive(
        replace(clean, signal=signal), seq, receiver, condition.digitiser, noise_seed,
        lambda: noisy(signal, std, noise_seed, None),
    )  # fmt: skip
    target, at = clean, order
    if fine is not code:
        target = once(
            condition.repeat, "fine", lambda: imaged(fine.sequence, condition.scanner)
        )
        at = _order(config, anatomy, protocol, fine, orders, order.device, True)[0]
    whole = as_received(receiver, target.signal)
    measured, reference = (
        (s[:, index] * (index >= 0)).reshape(s.shape[0], -1, n)
        for s, index in ((signal, order), (whole, at))
    )
    # A readout of a few slices is one of as many lines of the encoded slab, each with its share of the noise.
    std *= noise_level(condition.coils) / math.sqrt(bands_of(protocol))
    return SlabScan(measured, reference, std, read)
