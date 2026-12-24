"""The measurement ``(y, mask, maps)`` an OOD-gated pass reads off a batch (SPEC-LIFECYCLE-001 U9).

``data.coils.keep_measurement: validation`` puts it there: the validation batch then
carries ``measured_kspace`` (masked multi-coil k-space ``y``), ``mask``, the complex ESPIRiT
maps under ``sensitivity_complex`` and ``measurement_grid``, so ``y = mask * fft2c(maps * x)``
on that grid (:mod:`spectramr.data.plane.project.kept_measurement`). The maps are read under
``sensitivity_complex`` and never through ``resolve_coil_maps``: that resolver does not know
the complex spelling, and its ``sensitivity`` alias holds the magnitude maps.

On an ``acquired`` inference input the inference copy carries ``keep_measurement: acquired``:
the same four keys, with ``y`` the file's own k-space and ``mask`` its acquired phase-encode
lines (:mod:`spectramr.data.plane.project.acquired_measurement`), so this reader serves both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, get_args

import torch

from spectramr.data.batch_fields import batch_tensor
from spectramr.data.plane_spec.coil_keys import MEASURED_KSPACE_KEY
from spectramr.data.stage_common.stage_keys import COIL_MAPS_KEY, MEASUREMENT_GRID_KEY

__all__ = [
    "MEASUREMENT_KEYS",
    "MEASUREMENT_KNOB",
    "Measurement",
    "MeasurementContext",
    "measurement_grid",
    "require_measurement",
]

#: The knob that makes the loader keep the measurement; every refusal names it.
MEASUREMENT_KNOB = "data.coils.keep_measurement"

#: The batch keys a kept measurement consists of, in ``(y, mask, maps, grid)`` order.
MEASUREMENT_KEYS: tuple[str, ...] = (
    MEASURED_KSPACE_KEY,
    "mask",
    COIL_MAPS_KEY,
    MEASUREMENT_GRID_KEY,
)

#: Who asks: the predict-time gate, the ``fit_ood_gate`` calibration pass, or validation.
MeasurementContext = Literal["infer", "calibration", "validation"]


@dataclass(frozen=True, eq=False)
class Measurement:
    """``y``, ``mask`` and ``maps`` of one batch, as the loader delivered them.

    ``y`` is the masked multi-coil k-space, ``mask`` the sampling mask, ``maps`` the complex
    coil sensitivities, all on the acquisition grid. ``eq=False``: tensor fields have no
    boolean equality.
    """

    y: torch.Tensor
    mask: torch.Tensor
    maps: torch.Tensor


def measurement_grid(batch: Any) -> torch.Tensor | None:
    """The batch's ``measurement_grid``, or None when it did not keep its measurement."""
    return batch_tensor(batch, MEASUREMENT_GRID_KEY)


def require_measurement(batch: Any, context: MeasurementContext) -> Measurement:
    """The batch's kept measurement, or a raise naming ``data.coils.keep_measurement``.

    SPEC-LIFECYCLE-001 U9. Reads :data:`MEASUREMENT_KEYS` off a mapping or a
    ``TrainingBatch`` through :func:`~spectramr.data.batch_fields.batch_tensor` (a
    ``None`` or non-tensor value is absent). Any absent field raises ``ValueError`` naming
    every absent key, ``context`` and :data:`MEASUREMENT_KNOB`; a present field is returned
    as delivered (no copy, no device move). An unknown ``context`` raises.

    Cost: host-side, four dict lookups per batch; no tensor op, no device sync.
    """
    if context not in get_args(MeasurementContext):
        raise ValueError(
            f"require_measurement context {context!r} is not one of "
            f"{get_args(MeasurementContext)}."
        )
    fields = {key: batch_tensor(batch, key) for key in MEASUREMENT_KEYS}
    absent = [key for key, value in fields.items() if value is None]
    if absent:
        raise ValueError(
            f"the {context} batch carries no {absent} tensor: the kept measurement "
            f"{list(MEASUREMENT_KEYS)} is put on the batch only by "
            f"{MEASUREMENT_KNOB}: validation."
        )
    return Measurement(
        y=fields[MEASURED_KSPACE_KEY], mask=fields["mask"], maps=fields[COIL_MAPS_KEY]
    )
