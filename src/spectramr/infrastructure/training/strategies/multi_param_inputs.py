"""Everything a mapping network reads besides the images."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field

from .multi_param_acquisition import read_acquisition, read_neighbors
from .multi_param_contrast_sets import contrast_present
from .multi_param_terms import protocols_of
from .multi_param_universal import read_request, universal_block
from .sense_combined_input import unit_norm_maps

__all__ = ["network_inputs", "strategy_inputs"]


def network_inputs(
    network: Any,
    batch: Any,
    device: torch.device,
    mapping: Any,
    *,
    protocols: Any = None,
    request: Any = None,
) -> dict[str, Any]:
    """What ``network`` reads beside the images: each contrast's protocol, and its k-space, lines
    and coil maps when it enforces them. ``mapping``: ``training.multi_parameter``. ``protocols``:
    the protocol table when the caller keeps one, else the batch's."""
    network, inputs = unwrap_model(network), {}
    if (present := contrast_present(batch, device)) is not None:
        inputs["present"] = present
    if getattr(network, "reads_acquisition", False):
        extras = getattr(network, "acquisition_extras", ())
        withheld = getattr(mapping, "withheld_acquisition", ())
        inputs["acquisition"] = read_acquisition(batch, device, extras, withheld)
    if getattr(network, "reads_neighbors", False):
        inputs["neighbors"] = read_neighbors(batch, device)
    if getattr(network, "reads_protocols", False):
        inputs["protocols"] = _batch_protocols(batch) if protocols is None else protocols
    if request is not None:  # a caller that reads no synthesis
        inputs["request"] = request
    elif getattr(network, "synthesis", None) is not None:
        term = universal_block(mapping).synthesis
        adc = getattr(network, "predicts_adc", False)
        inputs["request"] = read_request(batch, term.contrasts, device, adc=adc)[:2]
    if not getattr(network, "reads_contrast_kspace", False):
        return inputs
    keys = ("contrast_kspace", "contrast_mask", "sensitivity_complex")
    found = [read_batch_field(batch, key) for key in keys]
    if absent := [k for k, v in zip(keys, found, strict=True) if v is None]:
        raise ValueError(f"the network enforces each contrast's k-space; the batch lacks {absent}")
    kspace, mask, maps = (v.to(device, non_blocking=True) for v in found)
    return {**inputs, "kspace": kspace, "mask": mask, "coil_maps": unit_norm_maps(maps)}


def _batch_protocols(batch: Any) -> Any:
    table = read_batch_field(batch, "acquisition_params")
    if table is None:
        raise ValueError("the network reads the protocols; the batch lacks them")
    return protocols_of(table)


def strategy_inputs(strategy: Any, batch: Any, request: Any = None) -> dict[str, Any]:
    """:func:`network_inputs` of a training strategy, which reads the protocols once: the table is
    on the device, and validation checks every batch against it."""
    network = strategy.env.generator
    reads = getattr(unwrap_model(network), "reads_protocols", False)
    if reads and not hasattr(strategy, "_session_protocols"):
        strategy._session_protocols = _batch_protocols(batch)
    table = strategy._session_protocols if reads else None
    return network_inputs(
        network, batch, strategy.device, strategy._mp_cfg, protocols=table, request=request
    )
