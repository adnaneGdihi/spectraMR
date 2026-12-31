"""The contrasts a session's patient gets (``data.scanner_twin.contrast_sets``), and the slots of those
it does not. A contrast that is not drawn is never simulated; its slot is zero and
``contrast_present`` says so. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.plane.datasets._scanner_twin_faults import PER_SCAN
from spectramr.data.plane.datasets._scanner_twin_play import timing_of
from spectramr.data.plane.datasets._scanner_twin_targets import Timing
from spectramr.data.rep_mask_patterns import seeded_generator

__all__ = ["input_contrasts", "kept_plays", "with_absent_contrasts"]

#: Keys of a session item with one row per input contrast.
_PER_CONTRAST = (
    "input", "observed_contrasts", "reference_contrasts", "contrast_kspace", "contrast_mask",
    "acquisition_vector",
)  # fmt: skip


def input_contrasts(config: Any, anatomy: str) -> list[str]:
    """The slots of a session of ``anatomy``."""
    return [name for name in config.protocol_of[anatomy] if name != config.target_protocol]


def kept_plays(config: Any, anatomy: str, item_seed: int, plays: list[tuple]) -> list[tuple]:
    """The scans of ``plays`` that the patient of ``item_seed`` gets: the target, the required
    protocols and as many others as the drawn count asks for."""
    if (block := config.contrast_sets) is None:
        return plays
    gen = seeded_generator("scanner_twin_contrast_set", item_seed)
    optional = [n for n in input_contrasts(config, anatomy) if n not in block.required]
    low, high = block.count
    count = int(torch.randint(low, high + 1, (1,), generator=gen))
    order = torch.randperm(len(optional), generator=gen).tolist()
    kept = {optional[i] for i in order[: count - len(block.required)]}
    kept |= {*block.required, config.target_protocol}
    return [play for play in plays if play[0] in kept]


def _nominal_scan(
    scanner: Any, anatomy: str, protocol: str, slice_mm: float, closed_form: bool
) -> tuple[Timing, float]:
    """The settings a scan of ``protocol`` would state, without scanning it: a batch's protocol
    table is the same whatever was drawn."""
    row = scanner.config.protocols[protocol]
    code = scanner.encoded(anatomy, protocol, slice_mm, scanner.acquired(protocol))[1]
    if row.closed_form and closed_form:
        timing = Timing(row.tr_ms, row.te_ms, 0.0, 90.0, 1)
    else:
        timing = timing_of(code)
    return timing, float(code.b_value)


def with_absent_contrasts(
    scanner: Any, anatomy: str, item: dict[str, Any], plays: list[tuple], maps: Any,
    condition: Any, row_of: Any,
) -> dict[str, Any]:  # fmt: skip
    """``item`` of the drawn ``plays``, with one slot per protocol of the anatomy and
    ``contrast_present`` ``[N_c]``. ``row_of(protocol, timing, b_value)`` is a row of the protocol table."""
    if (config := scanner.config).contrast_sets is None:
        return item
    names = input_contrasts(config, anatomy)
    drawn = [play[0] for play in plays if play[0] != config.target_protocol]
    at = torch.tensor([names.index(n) for n in drawn], device=item["scale"].device)
    present = torch.zeros(len(names), device=at.device)
    present[at] = 1.0

    def slots(value: torch.Tensor) -> torch.Tensor:
        out = value.new_zeros((len(names), *value.shape[1:]))
        out[at] = value
        return out

    out = {**item, "contrast_present": present}
    held = config.target_protocol is not None
    keys = [*_PER_CONTRAST, *(() if held else ("target", "lesion_cnr"))]
    keys += [key for key in PER_SCAN if key in item]
    out.update({key: slots(item[key]) for key in keys})
    table = dict(zip(drawn, item["acquisition_params"], strict=True))

    def row(name: str) -> dict[str, Any]:
        if name in table:
            return table[name]
        nominal = _nominal_scan(scanner, anatomy, name, maps.slice_mm, condition.closed_form)
        return row_of(config.protocols[name], *nominal)

    out["acquisition_params"] = [row(name) for name in names]
    return out
