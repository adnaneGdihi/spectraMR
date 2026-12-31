"""What the mapping strategy refuses beside timing drawn per item (``data.scanner_twin.protocols.*.draw``)."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_draw import drawn_timings

__all__ = ["check_drawn_timing"]


def check_drawn_timing(network: Any, cfg: Any, data: Any) -> None:
    """Refuse what reads one protocol table for a whole run."""
    twin = getattr(data, "scanner_twin", None)
    if twin is None or not (timed := drawn_timings(twin)):
        return
    for key, held in (
        ("model_kwargs.adc_from_diffusion", getattr(network, "reads_protocols", False)),
        ("training.multi_parameter.scan_policy", getattr(cfg, "scan_policy", None) is not None),
    ):
        if held:
            raise ValueError(
                f"{key} reads one protocol table for a whole batch, and "
                f"data.scanner_twin.protocols {timed} draw their timing per item"
            )
