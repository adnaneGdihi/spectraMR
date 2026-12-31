"""Field drift of temperature maps, removed by ``spectramr_io.thermometry.correct_drift``."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch

__all__ = [
    "DRIFT_REFERENCE",
    "drift_corrected",
    "drift_option",
    "lacks_reference",
    "post_solve_arrays",
    "split_reference",
]

#: The map (nonzero: tissue that is not heated) the drift is fitted over, on every route.
DRIFT_REFERENCE = "drift_reference"
_MAP = "temperature"
_ORDERS = range(4)


def drift_option(meta: Mapping[str, Any], order: int | None) -> int | None:
    """``drift_order``, refused for a method without a temperature or an order the library lacks."""
    if order is None:
        return None
    if _MAP not in {o[0] for o in meta["outputs"]}:
        raise ValueError(
            f"classical_recon: {meta['name']!r} returns no {_MAP}: remove drift_order."
        )
    if isinstance(order, bool) or order not in _ORDERS:
        raise ValueError(f"classical_recon: drift_order is one of {[*_ORDERS]}, got {order!r}.")
    return int(order)


def post_solve_arrays(order: int | None) -> tuple[str, ...]:
    """The arrays read after the solve, which the solver's row does not name."""
    return () if order is None else (DRIFT_REFERENCE,)


def lacks_reference(arrays: Iterable[str], order: int | None) -> str | None:
    """Why an item that states ``arrays`` cannot have its drift taken off, else ``None``."""
    if set(post_solve_arrays(order)) <= set(arrays):
        return None
    return f"drift_order reads the array {DRIFT_REFERENCE!r}, which the item does not state"


def split_reference(
    arrays: Mapping[str, torch.Tensor] | None, order: int | None
) -> tuple[Mapping[str, torch.Tensor] | None, torch.Tensor | None]:
    """The solver's own arrays and the drift reference, which no solver reads."""
    if order is None or arrays is None:
        return arrays, None
    own = {name: value for name, value in arrays.items() if name != DRIFT_REFERENCE}
    return own or None, arrays.get(DRIFT_REFERENCE)


def drift_corrected(result: Any, reference: torch.Tensor | None, order: int | None) -> Any:
    """``result`` with its temperature ``([B,] E, H, W)`` less the drift fitted over ``reference
    ([B,] H, W)``, on their device; ``result`` itself without an ``order``."""
    if order is None:
        return result
    from spectramr_io.thermometry import correct_drift

    if reference is None:
        raise ValueError(
            f"classical_recon: drift_order needs the map {DRIFT_REFERENCE!r} (nonzero where tissue "
            f"is not heated): data.quantitative.input_maps: [{DRIFT_REFERENCE}], or an array of "
            "that name in the item's record."
        )
    temperature = result.outputs[_MAP]
    if temperature.ndim == 3:
        temperature = correct_drift(temperature, reference, order=order)
    else:
        # The library takes one reference per call, and every item has its own.
        pairs = zip(temperature, reference, strict=True)
        temperature = torch.stack([correct_drift(t, r, order=order) for t, r in pairs])
    result.outputs[_MAP] = temperature
    return result
