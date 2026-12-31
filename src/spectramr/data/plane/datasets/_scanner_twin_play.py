"""A protocol played by the library's sequence engine, as the coil k-space of an item. All data is
SIMULATED."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import replace
from functools import wraps
from typing import Any, cast

import torch

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.data.plane.datasets._scanner_twin_averages import once
from spectramr.data.plane.datasets._scanner_twin_carried import wanted
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition, input_scan
from spectramr.data.plane.datasets._scanner_twin_dephasing import magnetic_rates
from spectramr.data.plane.datasets._scanner_twin_gridding import gridded
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_pulses import full_pulses, transmitted
from spectramr.data.plane.datasets._scanner_twin_receiver import (
    as_received,
    noise_level,
    receive,
)
from spectramr.data.plane.datasets._scanner_twin_spin import spin_options, with_physics
from spectramr.data.plane.datasets._scanner_twin_targets import Acquisition, Applied, Timing
from spectramr.infrastructure.physics.resolution_adjoint import zero_pad

__all__ = [
    "coils_of",
    "engine_options",
    "play_clean",
    "play_memory",
    "played_acquisition",
    "timing_of",
    "within_play_memory",
]


def _engine() -> Any:
    return part("protocols.*.family", "scanner_twin", ("play",))


def engine_options(config: Any, row: Any) -> dict[str, Any]:
    """How the sequence engine plays the protocol ``row``: what every play of it is called with."""
    out = {"min_amplitude": row.min_amplitude}
    if isinstance(config.r2_prime, dict):
        library = part("r2_prime", "functional_tissue", ("R2_PRIME_3T", "t2_prime_map"))
        out[_R2_PRIME] = {**library.R2_PRIME_3T, **config.r2_prime}
    if config.play_sum not in (None, "cells"):
        part("play_sum", "scanner_tissue", ("play_stack_tissues",))
        out["method"] = config.play_sum
    if row.pulses is not None:
        out["pulses"] = full_pulses(row.pulses)
        if row.pulses.transmit is not None:
            out[_TRANSMIT] = row.pulses.transmit
    return out | spin_options(config, row)


#: The transmit array of the pulses, whose fields ``play_clean`` puts on the grid of each layer.
_TRANSMIT = "transmit"
#: The one option that ``play_clean`` turns into a map of each layer.
_R2_PRIME = "r2_prime"


def _dephasing(layer: Any, options: Mapping[str, Any]) -> dict[str, Any]:
    if (table := options.get(_R2_PRIME)) is None:
        return {}
    library = part("r2_prime", "functional_tissue", ("t2_prime_map",))
    table = {**magnetic_rates(layer.label_names, record=layer.record), **table}
    return {"t2_prime_ms": library.t2_prime_map(layer, table=table)}


def play_memory(config: Any) -> Any:
    """The limit of ``play_memory_gib`` for the sequences played within it."""
    if (gib := config.play_memory_gib) is None:
        return nullcontext()
    return part("play_memory_gib", "play_memory", ("play_memory",)).play_memory(gib)


def within_play_memory(method: Callable[..., Any]) -> Callable[..., Any]:
    """``method`` of an object with a ``config``, run under that config's :func:`play_memory`."""

    @wraps(method)
    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        with play_memory(self.config):
            return method(self, *args, **kwargs)

    return run


def timing_of(code: Any) -> Timing:
    """Without the rounding of the file's sums, so that a spin echo played on one scanner and scanned in
    closed form on another states one protocol: the samples of a batch must."""
    times = (round(v, 6) for v in (code.tr_ms, code.te_ms, code.ti_ms, code.flip_deg))
    return Timing(*times, code.echo_train)


def _layers(maps: Any) -> tuple[Any, ...]:
    return getattr(maps, "layers", ()) or (maps,)


def play_clean(
    code: Any, maps: Any, scanner: Any, m: int, offset_mm: float, options: Mapping[str, Any]
) -> Any:
    """The encoded sequence, noise-free, the layers of a thick slice averaged as signals. ``options``
    are the ``engine_options`` of the protocol."""
    layers = _layers(maps)
    # An analytic patient's layers are the pools of one slice; only measured layers are stacked.
    pools = len(layers) > 1 and "anatomy" in layers[0].record
    step = 0.0 if pools else float(maps.slice_mm) / len(layers)
    given = {n: value for n, value in options.items() if n not in (_R2_PRIME, _TRANSMIT)}
    total = None
    for i, layer in enumerate(layers):
        if (array := options.get(_TRANSMIT)) is not None:
            given["pulses"] = transmitted(options["pulses"], array, layer, m, offset_mm)
        by, own = with_physics(given, code.sequence, layer, scanner)
        out = _engine().play(
            code.sequence, layer, by, matrix=pair(m), noise_seed=None,
            offset_mm=offset_mm + (i - (len(layers) - 1) / 2) * step, **own,
            **_dephasing(layer, options),
        )  # fmt: skip
        total = out.signal if total is None else total + out.signal
    return replace(out, signal=cast(torch.Tensor, total) / len(layers))


def _noise(clean: Any, seed: int) -> torch.Tensor:
    """The receiver noise of the scan ``clean`` states the level of, per readout."""
    noisy = part("protocols.*.family", "scanner_closed", ("noisy",)).noisy
    level = torch.as_tensor(clean.noise_std, dtype=torch.float32).repeat_interleave(
        torch.as_tensor(clean.samples)
    )
    unit = noisy(torch.zeros_like(clean.signal), 1.0, seed, None)
    return unit * level.to(unit.device)


def coils_of(scanner: Any, n: int | tuple[int, int]) -> torch.Tensor:
    """The object-grid coil maps at the pixels of the image: the mean of each pixel's cells."""
    maps = scanner.coil_maps
    parts = torch.view_as_real(maps).movedim(-1, 0)
    kernel = tuple(cells // size for cells, size in zip(maps.shape[-2:], pair(n), strict=True))
    pooled = torch.nn.functional.avg_pool2d(parts, kernel)
    return torch.view_as_complex(pooled.movedim(0, -1).contiguous())


def played_acquisition(
    code: Any, fine: Any, maps: Any, condition: Condition, *, matrix: tuple[int, int],
    lines: list[int], noise_seed: int, options: Mapping[str, Any],
    moving: Callable[..., Any] | None = None, recon: str = "gridding",
) -> Acquisition:  # fmt: skip
    """``code`` played at the acquired matrix with noise, errors and converter, of which ``lines`` are
    kept; and ``fine`` played at the matrix of the targets without them, on ``condition.target``.
    ``matrix`` is ``(acquired, target)``. Every line is played, so dropping lines leaves the echo train
    and the steady state of the full scan (retrospective undersampling). ``moving`` plays the input of
    a patient who moves. ``recon`` makes the images of a trajectory that is not Cartesian."""
    (m, n), fov = matrix, (float(maps.fov_mm[0]), float(maps.fov_mm[1]))
    condition, scanner, receiver = input_scan(condition, code.sequence, noise_seed, code)
    offset_mm = condition.offset_mm
    repeat = condition.repeat

    def plain(
        name: str, played: Any, by: Any, size: int, of: Any = maps, how: Any = options
    ) -> Any:  # fmt: skip
        return once(repeat, name, lambda: play_clean(played, of, by, size, offset_mm, how))

    clean = plain("clean", code, condition.scanner, m)
    signal, same = clean.signal, scanner is condition.scanner
    if moving is not None:
        rest = clean if same else None
        signal = moving(code, scanner, m, offset_mm, options, rest)
    elif not same:
        signal = play_clean(code, maps, scanner, m, offset_mm, options).signal
    std = float(clean.noise_std[0])
    signal = receive(
        replace(clean, signal=signal), code.sequence, receiver, condition.digitiser, noise_seed,
        lambda: signal + _noise(clean, noise_seed),
    )  # fmt: skip
    if fine is not code or condition.target is not None:
        seen, made_by = wanted(maps, condition)
        how = options
        if condition.target is not None:  # a uniform transmit field is not that of an array
            how = {name: value for name, value in options.items() if name != _TRANSMIT}
        clean = plain("reference", fine, made_by, n, seen, how)
    reference, _ = gridded(
        as_received(receiver, clean.signal), fine, m if fine is code else n, n, fov, recon=recon
    )
    measured, sampled = gridded(signal, code, m, n, fov, kept=lines, recon=recon)
    mask = zero_pad(sampled[None].float(), pair(n))
    return Acquisition(
        measured, reference, mask, as_received(receiver, coils_of(condition.scanner, n)), code.b_value,
        torch.tensor(std * noise_level(condition.coils), dtype=torch.float32, device=signal.device), m, timing_of(code),
        applied=(Applied.of(scanner, receiver, code.sequence),),
    )  # fmt: skip
