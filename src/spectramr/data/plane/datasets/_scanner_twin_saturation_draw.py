"""What one item of ``item: saturation`` draws from the ranges of ``data.scanner_twin``, and the
numbers that tell a network which scan it sees. All data is SIMULATED."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import torch

from spectramr.config.schemas.data.scanner_twin_draw import drawn_values
from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_saturation_draw import drawn_row
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_ranges import span, whole
from spectramr.data.plane.datasets._scanner_twin_targets import Timing, acquisition_vector
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["drawn_saturation", "scan_vectors"]


def drawn_saturation(row: Any, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """The ``saturation`` field of the item's config and its entry in the item's record; both empty
    where nothing is drawn."""
    if row is None or (draw := row.draw) is None:
        return {}, {}
    names = list(type(draw).model_fields)
    # One number per field of the block, drawn or not: adding a range moves no other draw.
    gen = generator_from_seed(derived_seed(seed, "saturation"))
    units = zip(names, torch.rand(len(names), generator=gen).tolist(), strict=True)
    values = {
        name: (whole if name == "pulses" else span)(ends, u)
        for name, u in units
        if (ends := getattr(draw, name)) is not None
    }
    return {"saturation": drawn_row(row, values)}, {"saturation": values}


def scan_vectors(
    config: Any, protocol: Any, maps: Any, std: float, scale: torch.Tensor
) -> dict[str, torch.Tensor]:
    """``acquisition_vector`` ``[I, 12]``, a row an image as the other kinds have it, and
    ``saturation_train`` ``[3]``: pulse length (ms), pulses and delay (ms). They are served where a run
    draws something. ``std`` is the noise of a k-space sample."""
    if not drawn_values(config):
        return {}
    row, lines = config.saturation, config.matrix if protocol.family == "echo_planar" else 1
    image = SimpleNamespace(
        timing=Timing(protocol.tr_ms, protocol.te_ms, 0.0, protocol.flip_deg, lines),
        b_value=protocol.b_value, matrix=config.matrix, noise_std=scale.new_tensor(std),
    )  # fmt: skip
    train = row.train
    return {
        "acquisition_vector": acquisition_vector(
            cast(Any, [image] * row.scan.images), maps, maps.field_t, scale,
            pair(config.matrix)[-1],
        ),
        "saturation_train": scale.new_tensor([train.pulse_ms, train.pulses, train.delay_ms]),
    }
