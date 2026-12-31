"""An item of several frames of one readout, the heart phases of a phase contrast scan or the images
of a saturation scan: which lines each frame samples, and the receiver. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_lines import sampled_lines
from spectramr.data.plane.datasets._scanner_twin_receiver import for_scan
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["frame_mask", "frame_plays", "received"]


def frame_plays(
    config: Any, protocol: str, preset: str, item_seed: int, *, frames: int, own: str | None
) -> tuple[torch.Generator, list[tuple[str, int, list[int]]]]:
    """``TwinScanner.plays`` of such an item. Its lines are the ``(frame, ky)`` positions, the frame
    outer. ``own`` names the stream that draws the lines of each frame; None: all sample the same."""
    gen = generator_from_seed(item_seed)
    noise_seed, mask_key = torch.randint(0, 2**62, (2,), generator=gen).tolist()
    n, scanner = config.matrix, config.scanners[preset]
    support = torch.ones(n, dtype=torch.bool)
    if own is None:
        rows = [sampled_lines(scanner, support, mask_key)] * frames
    else:
        keys = [derived_seed(mask_key, f"{own}.{t}") for t in range(frames)]
        rows = [sampled_lines(scanner, support, key) for key in keys]
    return gen, [(protocol, noise_seed, [t * n + y for t, row in enumerate(rows) for y in row])]


def frame_mask(lines: list[int], frames: int, n: int, device: torch.device) -> torch.Tensor:
    """``[frames, n, n]``, 1 on the ``lines`` of :func:`frame_plays`."""
    sampled = torch.zeros(frames * n, device=device)
    sampled[torch.as_tensor(lines, device=device)] = 1.0
    return sampled.reshape(frames, n, 1).repeat(1, 1, n)


def received(
    signal: torch.Tensor, std: float, seed: int, digitiser: Any,
    share: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:  # fmt: skip
    """``[coils, samples]`` with the receiver noise and one gain of the converter for all of it. ``share``
    gives samples that are one readout the same noise."""
    noise = part("item", "scanner_closed", ("noisy",)).noisy(torch.zeros_like(signal), std, seed, None)
    signal = signal + (noise if share is None else share(noise))
    if digitiser is None:
        return signal
    library = part("scanners.*.digitiser", "digitiser", ("digitise",))
    return library.digitise(signal, for_scan(digitiser, seed), std)[0]
