"""The blocks a scan session is made of: what each holds, in which units, and in which orders a
model may read them. Values are physical outside the model and of order 1 inside it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

from spectramr.core.map_units import FIELD_UNITS, MAP_FLOOR, MAP_UNITS
from spectramr.core.scan_faults import FAULT_NAMES, MOTION_STEPS, decode_strength, encode_strength

__all__ = [
    "BLOCKS",
    "DIRECTIONS",
    "SETTINGS",
    "Block",
    "Direction",
    "Instance",
    "block_order",
    "instances_of",
    "setting_column",
]

#: The columns of ``acquisition_vector`` and the size each is compressed around, then ``formula``: 1
#: for a scan that the signal formulas describe, 0 for one after contrast agent, of labelled blood, ...
SETTINGS: dict[str, float] = {
    "tr_s": 1.0, "te_s": 0.05, "ti_s": 1.0, "flip_rad": 1.0, "b_ms_um2": 1.0, "voxel_y_mm": 1.0,
    "voxel_x_mm": 1.0, "voxel_z_mm": 5.0, "field_t": 1.0, "log10_field": 1.0, "noise": 0.05,
    "echo_train_100": 0.1, "formula": 1.0,
}  # fmt: skip
_MAP_UNITS = tuple(MAP_UNITS[name] for name in ("t1", "t2", "pd", "adc"))
_FIELD_UNITS = tuple(FIELD_UNITS[name] for name in ("b0_hz", "b1"))

Code = Callable[[torch.Tensor], torch.Tensor]


def setting_column(name: str) -> int:
    """The column of ``name`` in ``acquisition_vector`` and in the block ``settings``."""
    return list(SETTINGS).index(name)


def _same(value: torch.Tensor) -> torch.Tensor:
    return value


def _setting_code(value: torch.Tensor) -> torch.Tensor:
    return torch.asinh(value / value.new_tensor(tuple(SETTINGS.values())))


def _setting_value(code: torch.Tensor) -> torch.Tensor:
    return torch.sinh(code) * code.new_tensor(tuple(SETTINGS.values()))


def _units(like: torch.Tensor) -> torch.Tensor:
    return like.new_tensor(_MAP_UNITS)[:, None, None]


def _map_code(value: torch.Tensor) -> torch.Tensor:
    code = (value / _units(value)).clamp_min(MAP_FLOOR)
    pd = code[..., 2:3, :, :]
    return torch.cat([code[..., :2, :, :].log(), pd, code[..., 3:, :, :].log()], dim=-3)


def _map_value(code: torch.Tensor) -> torch.Tensor:
    # Bounded, so an untrained head cannot overflow the signal formulas.
    t, pd, adc = code.clamp(-7.0, 4.0).split((2, 1, 1), dim=-3)
    return torch.cat([t.exp(), pd.clamp_min(0.0), adc.exp()], dim=-3) * _units(code)


def _field_code(value: torch.Tensor) -> torch.Tensor:
    offset, scale = value.new_tensor(_FIELD_UNITS).unbind(1)
    return (value - offset[:, None, None]) / scale[:, None, None]


def _field_value(code: torch.Tensor) -> torch.Tensor:
    offset, scale = code.new_tensor(_FIELD_UNITS).unbind(1)
    return code * scale[:, None, None] + offset[:, None, None]


@dataclass(frozen=True)
class Block:
    """``channels`` numbers per pixel of an image block, per scan of a vector block.

    ``kind``: ``image``, ``vector`` (a mixture density: several answers, each with a probability)
    or ``faults`` (each present or not, and how strong).
    """

    kind: str
    channels: int
    per_scan: bool
    encode: Code = _same
    decode: Code = _same


#: ``coils`` holds the real and imaginary part of each coil; its width is ``channels`` a coil.
BLOCKS: dict[str, Block] = {
    "object": Block("image", 4, False, _map_code, _map_value),  # T1, T2 (ms), PD, ADC (mm^2/s)
    "field": Block("image", 2, False, _field_code, _field_value),  # B0 offset (Hz), relative B1
    "coils": Block("image", 2, False),
    "settings": Block("vector", len(SETTINGS), True, _setting_code, _setting_value),
    "motion": Block("vector", 6 * MOTION_STEPS, True),  # path of the head (mm, degrees)
    "faults": Block("faults", len(FAULT_NAMES), True, encode_strength, decode_strength),
    "scan": Block("image", 1, True),  # magnitude of the measurement
    "clean": Block("image", 1, True),  # the image without faults
}


class Direction(NamedTuple):
    """The stages a session is read in; the blocks of one stage are shuffled. The first ``by_scan`` stages
    run scan by scan, so a scan is predicted from its settings and the scans before it."""

    stages: tuple[tuple[str, ...], ...]
    by_scan: int = 0


_SESSION, _CAUSES = ("object", "field", "coils"), ("settings", "motion", "faults")
DIRECTIONS: dict[str, Direction] = {
    "forward": Direction((_SESSION, _CAUSES, ("scan",), ("clean",))),
    # ``clean`` is an answer beside the others: a measured scan comes without it.
    "mapping": Direction((("scan", "settings"), ("clean", *_SESSION, "motion", "faults"))),
    "backward": Direction((("scan",), ("clean", *_CAUSES), _SESSION)),
    "session": Direction(
        (("settings",), ("scan",), ("clean", *_SESSION, "motion", "faults")), by_scan=2
    ),
    "random": Direction((tuple(BLOCKS),)),
}

#: A block and the scan it belongs to; 0 for a block of the whole session.
Instance = tuple[str, int]


def instances_of(names: Sequence[str], scans: int) -> list[Instance]:
    """The instances of the blocks ``names``, in the order of :data:`BLOCKS`."""
    if unknown := sorted(set(names) - set(BLOCKS)):
        raise ValueError(f"blocks {unknown} are not of {tuple(BLOCKS)}")
    return [(n, i) for n in BLOCKS if n in names for i in range(scans if BLOCKS[n].per_scan else 1)]


def block_order(
    direction: str, instances: Sequence[Instance], generator: torch.Generator | None = None
) -> list[Instance]:
    """``instances`` in the order ``direction`` reads them, shuffled within each stage: all scans of a
    block together, as :meth:`ScanWorldModel.generate` answers them, unless there is one stage alone."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction {direction!r} is not one of {tuple(DIRECTIONS)}")
    stages, by_scan = DIRECTIONS[direction]
    stage = {name: s for s, names in enumerate(stages) for name in names}

    names = torch.randperm(len(BLOCKS), generator=generator).tolist()
    place = dict(zip(BLOCKS, names if len(stages) > 1 else [0] * len(BLOCKS), strict=True))

    def key(one: Instance) -> tuple[int, int, int]:
        name, scan = one
        turn = scan if stage[name] < by_scan else len(instances) * bool(by_scan)
        return turn, stage[name], place[name]

    shuffled = torch.randperm(len(instances), generator=generator).tolist()
    return sorted((instances[i] for i in shuffled), key=key)
