"""The (contrast, field) coordinate ``u`` of an operator-identification batch."""

from __future__ import annotations

import math
from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field

# The one field the data layer's M4Raw route serves, used only when conditioning is off.
_UNCONDITIONED_FIELD_T = 0.3


def resolve_conditioning(
    op_cfg: Any, batch_size: int, device: torch.device, batch: Any = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(contrast_idx, field_coord)`` from the batch, or the declared unconditioned constant."""
    if not op_cfg.contrast_field_conditioning:
        # Declared unconditioned: one constant coordinate (M4Raw's 0.3 T, contrast 0).
        contrast_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
        beta = math.log10(_UNCONDITIONED_FIELD_T)
        return contrast_idx, torch.full((batch_size,), beta, device=device)
    contrast_idx = read_batch_field(batch, "contrast_idx", "contrast_id")
    field_coord = read_batch_field(batch, "field_coord")
    if field_coord is None:
        field_t = read_batch_field(batch, "field_strength_t")
        if field_t is not None:
            field_coord = torch.log10(torch.as_tensor(field_t).float())
    missing = [
        n
        for n, v in (("contrast_idx", contrast_idx), ("field_coord/field_strength_t", field_coord))
        if v is None
    ]
    if missing:
        raise ValueError(
            "operator_id.contrast_field_conditioning=true needs "
            f"{' and '.join(missing)} on the batch, and this batch carries none. "
            "Supply them from the data layer or set contrast_field_conditioning: false."
        )
    contrast_idx = contrast_idx.to(device).reshape(-1).long()
    # M4Raw's PD index is 3 while the declared vocabulary is T1/T2/FLAIR; async, so no host sync.
    torch._assert_async(
        (contrast_idx < int(op_cfg.num_contrasts)).all(),
        f"contrast_idx outside operator_id.num_contrasts={op_cfg.num_contrasts}",
    )
    field_coord = field_coord.to(device).reshape(-1).float()
    return contrast_idx, field_coord
