"""``data.scanner_twin.fat_spectrum``: fat with the six lines of its spectrum in the place of one, in input and target
alike. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from spectramr.data.plane.datasets._scanner_twin_library import part

__all__ = ["fat_line_facts", "lines_of_slab", "with_fat_lines"]


def with_fat_lines(config: Any, maps: Any) -> Any:
    """The slice ``maps`` with its fat in lines, after every other option of the patient."""
    if not config.fat_spectrum or isinstance(maps, list):  # a slab is played by ``lines_of_slab``
        return maps
    return part("fat_spectrum", "fat_spectrum", ("fat_lines",)).fat_lines(maps)


def lines_of_slab(config: Any, image: Callable[..., Any]) -> Callable[..., Any]:
    """``image``, a scan of a slab, once for each line."""
    if not config.fat_spectrum:
        return image
    library = part("fat_spectrum", "fat_spectrum", ("play_lines",))

    def scan(
        seq: Any, layers: Any, scanner: Any, *, noise_seed: Any, lines: Any = None, **given: Any
    ) -> Any:
        # ``lines`` of the library's function are those of fat, not the readouts.
        run = image if lines is None else partial(image, lines=lines)
        return library.play_lines(seq, layers, scanner, noise_seed=noise_seed, run=run, **given)

    return scan


def fat_line_facts(config: Any) -> dict[str, Any]:
    """The provenance: ``{line: [ppm, share, where it comes from]}``."""
    if not config.fat_spectrum:
        return {}
    rows = part("fat_spectrum", "fat_spectrum", ("FAT_LINES",)).FAT_LINES
    return {"fat_spectrum": {row.name: [row.ppm, row.share, row.status] for row in rows}}
