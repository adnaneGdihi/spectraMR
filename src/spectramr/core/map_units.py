"""Units that bring the maps of a session to order 1, for training, scoring and tokens alike."""

from __future__ import annotations

__all__ = ["FIELD_UNITS", "MAP_FLOOR", "MAP_UNITS"]

#: Quantitative maps and the unit their errors are floored in (ms, ms, relative, mm^2/s, the
#: images' scale).
MAP_UNITS = {"t1": 1000.0, "t2": 100.0, "pd": 1.0, "adc": 1e-3, "perfusion": 5e-3}
#: Share of the unit below which a map counts as that share.
MAP_FLOOR = 1e-3
#: ``(offset, scale)`` of the off-resonance (Hz) and of the relative transmit field.
FIELD_UNITS = {"b0_hz": (0.0, 30.0), "b1": (1.0, 0.1)}
