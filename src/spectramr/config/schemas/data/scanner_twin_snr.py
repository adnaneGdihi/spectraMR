"""``data.scanner_twin.scanners.*.snr0``: the noise level of a scanner, given or by the name of one."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_ask import ask

__all__ = ["check_snr", "named_snr", "snr_row"]


def snr_row(name: str, key: str = "scanner_twin.scanners.*.snr_preset") -> Any:
    """The library's ``SnrPreset`` of ``name``: its value, field, status and what it stands on."""

    def row(library: Any) -> Any:
        library.snr_preset(name)
        return library.SNR_PRESETS[name]

    return ask(key, "snr_presets", ("SNR_PRESETS", "snr_preset"), row)


def named_snr(given: Any) -> Any:
    """The input ``given`` of a scanner with the ``snr0`` and ``snr0_field_t`` that its ``snr_preset`` names.
    Either beside the name must say the same, as a dump does."""
    if not isinstance(given, dict) or (name := given.get("snr_preset")) is None:
        return given
    row = snr_row(name)
    snr0, field_t = given.get("snr0") or {}, given.get("snr0_field_t", row.field_t)
    if field_t != row.field_t or not isinstance(snr0, dict) or {*snr0.values()} - {row.snr0}:
        raise ValueError(
            "scanner_twin.scanners.*.snr_preset stands for snr0 and snr0_field_t: leave both out"
        )
    return given | {"snr0": dict.fromkeys(ANATOMIES, row.snr0), "snr0_field_t": row.field_t}


def check_snr(preset: Any) -> None:
    key = "scanner_twin.scanners.*"
    if not preset.snr0:
        raise ValueError(f"{key} needs snr0 per anatomy or the name of a snr_preset")
    if any(v <= 0 for v in preset.snr0.values()):
        raise ValueError(f"{key}.snr0 must be positive: {preset.snr0}")
