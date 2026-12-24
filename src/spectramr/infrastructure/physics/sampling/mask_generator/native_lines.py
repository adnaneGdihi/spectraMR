"""The static Cartesian line masks, drawn by ``spectramr_io.masks.line_mask_into``.

A mask is a host array: the caller moves it to the run's device. Random families draw from the
extension's Philox stream keyed by ``seed``, so they equal NumPy's MT19937 draws in distribution only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from spectramr.core.native_extension import extension_submodule

from ..mask_type import MaskType

masks = extension_submodule("the static line masks", "masks", ("line_mask_into",))

#: ``MaskType`` -> (extension line kind, the owner's defaults for the knobs a caller leaves out).
_LINES: dict[MaskType, tuple[str, dict[str, float]]] = {
    MaskType.UNIFORM_CARTESIAN: ("cartesian", {"center_fraction": 0.08, "decay_power": 2.0}),
    MaskType.CARTESIAN_LINES: ("cartesian", {"center_fraction": 0.08, "decay_power": 2.0}),
    MaskType.EQUISPACED: ("equispaced", {"center_fraction": 0.08}),
    MaskType.GAUSSIAN: ("gaussian", {"center_fraction": 0.08, "std_scale": 2.5}),
    MaskType.RANDOM: ("random", {"center_fraction": 0.08, "min_gap": 2}),
    MaskType.VARIABLE_DENSITY: ("variable_density", {"center_fraction": 0.1, "density_power": 1.5}),
    MaskType.CARTESIAN_PERIPHERAL: ("peripheral", {"center_skip_fraction": 0.08}),
}
LINE_MASK_TYPES = frozenset(_LINES)

#: The owner's seed when neither the generator nor the call names one.
_DEFAULT_SEED = 42


def line_mask(
    mask_type: MaskType,
    shape: tuple[int, ...],
    acceleration: float,
    owner_seed: int | None,
    **kwargs: Any,
) -> torch.Tensor:
    """``(H, W)`` float32 mask of ``mask_type`` along ``H`` (``(C, H, W)`` for the peripheral type).

    ``shape`` is ``(H, W)`` or ``(C, H, W)``. Only the knobs of ``mask_type`` are read from ``kwargs``;
    ``owner_seed`` (the generator's) falls back to ``kwargs["seed"]`` and then 42.
    """
    kind, defaults = _LINES[mask_type]
    if len(shape) not in (2, 3):
        raise ValueError(f"a {mask_type.value} mask needs shape (H, W) or (C, H, W), got {shape}")
    height, width = int(shape[-2]), int(shape[-1])
    params = {k: kwargs.get(k, v) for k, v in defaults.items()}
    params["acceleration"] = float(acceleration)
    draw_seed = owner_seed if owner_seed is not None else kwargs.get("seed", _DEFAULT_SEED)
    lines = np.zeros(height, dtype=np.uint8)
    masks.line_mask_into(kind, params, lines, seed=int(draw_seed))
    plane = torch.from_numpy(lines).to(torch.float32).unsqueeze(1).expand(height, width)
    if mask_type is MaskType.CARTESIAN_PERIPHERAL and len(shape) == 3:
        return plane.unsqueeze(0).expand(shape).clone()
    return plane.contiguous()
