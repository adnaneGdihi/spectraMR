"""``data.scanner_twin.saturation.draw``: the saturation train and the offset of a magnetisation
transfer pair, drawn per item. The number of images and the offsets of a CEST series stay fixed: a
network has one channel an image, and a target names its offsets."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["SaturationDrawSchema", "check_saturation_draw", "drawn_row", "scan_corners"]

Range = tuple[float, float]
_KEY = "scanner_twin.saturation.draw"
#: The ranges that replace a number of ``saturation.train``.
TRAIN_DRAWS = ("b1_ut", "pulse_ms", "pulses", "delay_ms")


class SaturationDrawSchema(BaseModel):
    """Ranges drawn uniformly per item; the declared value beside each is its nominal."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    b1_ut: Range | None = None
    pulse_ms: Range | None = None
    pulses: tuple[int, int] | None = None
    delay_ms: Range | None = None
    offset_hz: Range | None = Field(None, description="scan.kind: magnetisation_transfer alone.")

    @model_validator(mode="after")
    def validate_ranges(self) -> SaturationDrawSchema:
        given = {n: v for n in type(self).model_fields if (v := getattr(self, n)) is not None}
        if not given:
            raise ValueError(f"{_KEY} draws nothing: give a range or leave the block out")
        for name, (low, high) in given.items():
            if not low < high:
                raise ValueError(f"{_KEY}.{name} needs low < high, got {low, high}")
        return self


def check_saturation_draw(row: Any) -> None:
    """Each range of ``row``, the ``saturation`` block, holds its nominal and is read. Whether a scan
    can be made of its ends is the library's to say."""
    if (draw := row.draw) is None:
        return
    nominal = {name: getattr(row.train, name) for name in TRAIN_DRAWS}
    if (span := draw.offset_hz) is not None:
        if row.scan.kind != "magnetisation_transfer":
            raise ValueError(f"{_KEY}.offset_hz is read by scan.kind: magnetisation_transfer alone")
        if span[0] <= 0 <= span[1]:
            raise ValueError(f"{_KEY}.offset_hz must not hold the water line at 0 Hz, got {span}")
        nominal["offset_hz"] = row.scan.offset_hz
    for name, value in nominal.items():
        span = getattr(draw, name)
        if span is not None and not span[0] <= value <= span[1]:
            raise ValueError(
                f"{_KEY}.{name}: the declared value {value} is the nominal and must be in {span}"
            )


def _corners(draw: Any, skip: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """Every combination of the ends of the ranges of ``draw``; without one, the nominal alone."""
    ends = {} if draw is None else {k: v for k, v in draw if v is not None and k not in skip}
    return [dict(zip(ends, at, strict=True)) for at in itertools.product(*ends.values())]


def drawn_row(row: Any, values: dict[str, Any]) -> Any:
    """The ``saturation`` block with ``values`` in place of its nominal ones."""
    train = {k: v for k, v in values.items() if k in TRAIN_DRAWS}
    scan = {k: v for k, v in values.items() if k not in TRAIN_DRAWS}
    return row.model_copy(
        update={
            "train": row.train.model_copy(update=train),
            "scan": row.scan.model_copy(update=scan),
        }
    )


def scan_corners(protocol: Any, row: Any) -> Iterator[tuple[Any, Any, dict[str, Any]]]:
    """``(protocol, saturation block, drawn values)`` at every corner of their ranges. A train fits
    the repetition or not by a sum of these times, so what holds at the corners holds between."""
    for timing in _corners(protocol.draw, skip=("averages",)):
        for values in _corners(row.draw):
            yield protocol.model_copy(update=timing), drawn_row(row, values), timing | values
