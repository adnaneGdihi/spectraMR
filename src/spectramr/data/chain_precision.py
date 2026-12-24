"""The two casts a loader chain makes: lift held data to compute at entry, narrow it at exit.

The chain built by ``_compose_copying_once`` is the only place these run. At entry every image
or tensor of the subject held narrower than the compute precision (float16, bfloat16, complex32)
is lifted to compute, and ``double`` data read for a float32 run is cast down to it, once and
for good (served at compute); inside the chain nothing casts, and the FFTs follow their input. At exit
the lifted entries go back to the dtype they arrived in. In ``half`` mode the real image and
k-space payloads go to float16 and the complex ones to float16 channel-stacked pairs (torch has
no usable half complex), named in ``PAIR_MARKER`` for the device hook that rebuilds them
(``data/collation/device_lift.py``); served k-space that is not normalized is refused there.
In the default plan (held single, compute float32) neither step finds anything to cast.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.batch_fields import PAIR_MARKER
from spectramr.data.collation.device_lift import hold_as_pair
from spectramr.data.collation.precision_guard import CHECKED_KEYS
from spectramr.data.precision import PrecisionPlan

_NARROW = (torch.float16, torch.bfloat16, torch.complex32)
_WIDE = (torch.float64, torch.complex128)


def _is_image(value: Any) -> bool:
    # Duck-typed: any torchio-API image, whichever class the members were built from.
    return hasattr(value, "set_data") and isinstance(getattr(value, "data", None), torch.Tensor)


def _entries(subject: Any) -> dict[str, torch.Tensor]:
    out = {}
    for key, value in subject.items():
        data = value.data if _is_image(value) else value
        if isinstance(data, torch.Tensor) and (data.is_floating_point() or data.is_complex()):
            out[key] = data
    return out


def _put(subject: Any, key: str, tensor: torch.Tensor) -> None:
    value = subject[key]
    if _is_image(value):
        value.set_data(tensor)
    else:
        subject[key] = tensor
        if hasattr(subject, "update_attributes"):
            subject.update_attributes()


def lift(subject: Any, plan: PrecisionPlan) -> dict[str, torch.dtype]:
    """Bring every entry to compute; returns the keys lifted from a narrower held dtype.

    ``double`` read for a float32 run is cast down here once and served at compute, so those
    keys are not returned and stay at compute at the exit.
    """
    lifted = {}
    for key, data in _entries(subject).items():
        wider = plan.casts_down_at_entry and data.dtype in _WIDE
        if data.dtype in _NARROW or wider:
            if not wider:
                lifted[key] = data.dtype
            _put(subject, key, data.to(plan.compute_dtype(data.dtype)))
    return lifted


def narrow(subject: Any, plan: PrecisionPlan, lifted: dict[str, torch.dtype]) -> None:
    """Return the lifted entries to their held dtype; in ``half`` mode also hold the payloads."""
    entries = _entries(subject)
    held = dict(lifted)
    if plan.mode == "half":
        held.update(_hold_half(subject, plan, entries))
    for key, dtype in held.items():
        data = entries.get(key)
        # A key the chain turned complex or into another precision is not this entry any more.
        if data is not None and not dtype.is_complex and data.dtype == plan.compute:
            _put(subject, key, data.to(dtype))


def _hold_half(subject: Any, plan: PrecisionPlan, entries: dict[str, torch.Tensor]) -> dict:
    """Pair the complex payloads in place, name them, and return the real ones to narrow."""
    raw = sorted(
        k for k in ("kspace", "masked_kspace") if k in entries and not plan.kspace_normalized
    )
    if raw:
        raise ValueError(
            f"data.precision.mode='half' serves {raw} without k-space normalization: float16 "
            "overflows or flushes raw-unit k-space. Enable "
            "data.processing.enable_kspace_normalization, or use data.precision.mode='single'."
        )
    real, paired = {}, []
    for key in CHECKED_KEYS:
        data = entries.get(key)
        if data is None:
            continue
        if data.dtype == plan.compute_complex:
            _put(subject, key, hold_as_pair(data))
            paired.append(key)
        elif data.dtype == plan.compute:
            real[key] = torch.float16
    subject[PAIR_MARKER] = ",".join(paired)
    return real


__all__ = ["lift", "narrow"]
