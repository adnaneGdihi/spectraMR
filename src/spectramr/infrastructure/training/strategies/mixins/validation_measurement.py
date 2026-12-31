"""The kept measurement of a validation batch and its k-space projections.

Split out of ``validation_context``: ``y_kspace``, ``mask`` and ``coil_maps`` on the
acquisition grid (:class:`MeasurementOperands`), the repetition swap and the
coil-manifold projection of a k-space prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.core.coil_map_names import COIL_MAP_ALIASES
from spectramr.core.metrics.coil_manifold import (
    as_complex_coils,
    as_interleaved,
    project_kspace_onto_manifold,
)
from spectramr.data.measurement_fields import measurement_grid, require_measurement

from .validation_context import batch_tensor, flatten_like, fold_depth

__all__ = [
    "MeasurementOperands",
    "coil_maps",
    "measured_kspace",
    "measurement_operands",
    "project_prediction",
    "simulated_kspace",
    "simulates_scans",
    "with_measurement",
]


def with_measurement(batch_context: dict[str, Any], kspace: torch.Tensor) -> dict[str, Any]:
    """``batch_context`` with ``measured_kspace`` replaced by ``kspace`` in its layout.

    For a strategy whose validation forward reads the measurement from the context
    rather than from the tensor it is handed (EI, SSDU): the second-repetition
    forward runs on this, so ``pred_alt`` is the estimate from ``input_alt`` (#2593).
    The mask and maps stay: ``input_alt`` is masked by the same ``M_1``.
    """
    current = batch_context.get("measured_kspace")
    if current is None:
        raise ValueError("the validation context carries no measured_kspace to replace.")
    if torch.is_complex(current) != torch.is_complex(kspace):
        kspace = (
            as_interleaved(kspace)
            if torch.is_complex(kspace)
            else as_complex_coils(kspace, name="input_alt")
        )
    # ``input_alt`` arrives with depth folded into the batch; a unit trailing depth
    # is the only difference a plain view can undo without reordering slices.
    if kspace.dim() == current.dim() - 1 and current.shape[-1] == 1:
        kspace = kspace.unsqueeze(-1)
    if kspace.shape != current.shape:
        raise ValueError(
            f"input_alt {tuple(kspace.shape)} cannot replace measured_kspace "
            f"{tuple(current.shape)}: the two repetitions must share one layout."
        )
    return {**batch_context, "measured_kspace": kspace.to(current.device)}


@dataclass(frozen=True)
class MeasurementOperands:
    """``y_kspace``, ``mask`` and ``coil_maps`` of a batch that kept its measurement.

    All three sit on the acquisition grid, depth folded into the batch:
    ``y_kspace`` ``(N, C, H, W)`` complex, ``mask`` ``(N, 1, H, W)``, ``coil_maps``
    ``(N, C, H, W)`` complex. The loop centre-pads the image to the training crop, and
    zero-padding an image resamples its k-space, so y is never padded; ``window`` is
    ``(top, left, H, W)`` of the acquisition grid inside the padded image, and
    ``y = mask * fft2c(coil_maps * crop(x_pad))`` for ``x_pad`` in the padded layout.
    """

    y_kspace: torch.Tensor
    mask: torch.Tensor
    coil_maps: torch.Tensor
    window: tuple[int, int, int, int]

    def crop(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` in the padded layout cut to the acquisition grid."""
        top, left, height, width = self.window
        return x[..., top : top + height, left : left + width]

    def maps_like(self, like: torch.Tensor) -> torch.Tensor:
        """The maps zero-padded into ``like``'s grid: image-domain, so they pad with the image."""
        top, left, height, width = self.window
        pad_h, pad_w = like.shape[-2] - height, like.shape[-1] - width
        return torch.nn.functional.pad(self.coil_maps, (left, pad_w - left, top, pad_h - top))


def _on_grid(tensor: torch.Tensor, rows: int, height: int, width: int, name: str) -> torch.Tensor:
    """``tensor`` with depth folded, centre-cropped back to ``(height, width)``."""
    tensor, _ = fold_depth(tensor)
    if tensor.ndim != 4 or tensor.shape[0] != rows:
        raise ValueError(
            f"kept measurement field {name!r} has shape {tuple(tensor.shape)}; expected "
            f"{rows} slices in (N, C, H, W)."
        )
    pad_h, pad_w = tensor.shape[-2] - height, tensor.shape[-1] - width
    if pad_h < 0 or pad_w < 0:
        raise ValueError(
            f"kept measurement field {name!r} {tuple(tensor.shape)} is smaller than the "
            f"acquisition grid ({height}, {width})."
        )
    top, left = pad_h // 2, pad_w // 2
    return tensor[..., top : top + height, left : left + width]


def measurement_operands(batch_data: Any, like: torch.Tensor) -> MeasurementOperands | None:
    """The kept ``(y, mask, maps)`` of ``batch_data`` aligned to ``like``'s rows, or None.

    ``like`` is any validation tensor in the loop's layout (the prediction): its slice count
    must match, and its spatial extent fixes the crop window. A batch without
    ``measurement_grid`` did not declare ``data.coils.keep_measurement`` and returns None.
    """
    grid = measurement_grid(batch_data)
    if grid is None:
        return None
    sizes = {tuple(int(v) for v in row) for row in grid.reshape(-1, 2).tolist()}
    if len(sizes) != 1:
        raise ValueError(f"one validation batch spans acquisition grids {sorted(sizes)}.")
    height, width = sizes.pop()
    rows = like.shape[0]
    kept = require_measurement(batch_data, "validation")
    fields = {}
    for key, value in (
        ("measured_kspace", kept.y),
        ("mask", kept.mask),
        ("sensitivity_complex", kept.maps),
    ):
        fields[key] = _on_grid(value, rows, height, width, key).to(like.device, non_blocking=True)
    pad_h, pad_w = like.shape[-2] - height, like.shape[-1] - width
    if pad_h < 0 or pad_w < 0:
        raise ValueError(
            f"the validation tensor {tuple(like.shape)} is smaller than the acquisition grid "
            f"({height}, {width}); it was cropped, and a crop is not invertible."
        )
    return MeasurementOperands(
        y_kspace=as_complex_coils(fields["measured_kspace"], name="measured_kspace"),
        mask=fields["mask"],
        coil_maps=fields["sensitivity_complex"],
        window=(pad_h // 2, pad_w // 2, height, width),
    )


def measured_kspace(input_batch: torch.Tensor) -> torch.Tensor:
    """The model's k-space input as complex coils, the ``y_kspace`` convention."""
    return as_complex_coils(input_batch, name="input")


def simulates_scans(config: Any) -> bool:
    """Whether the arm's batches carry one simulated multi-coil measurement per image."""
    data = getattr(config, "data", None)
    # Every arm carries the twin's defaults, so only the dataset type tells a simulator arm.
    if getattr(data, "dataset_type", None) != "scanner_twin":
        return False
    return ITEM_KINDS[data.scanner_twin.item].one_measurement


def simulated_kspace(batch_data: Any, like: torch.Tensor) -> torch.Tensor:
    """The coil k-space ``y = mask * fft2c(sensitivity_complex * x)`` a simulated scan serves."""
    served = batch_tensor(batch_data, "measured_kspace")
    if served is None:
        raise ValueError(
            "a validation batch of data.scanner_twin (item: scan) has no measured_kspace, "
            "which its context metrics read."
        )
    return as_complex_coils(flatten_like(served, like, name="measured_kspace"), name="measured_kspace")


#: The complex spelling first: ``espirit_sensitivity`` writes the magnitude under
#: ``sensitivity`` beside it, and ``BatchAdapter`` binds THAT to ``coil_maps``.
COIL_MAP_KEYS: tuple[str, ...] = ("sensitivity_complex", *COIL_MAP_ALIASES)


def coil_maps(batch_data: Any, like: torch.Tensor) -> tuple[torch.Tensor | None, str | None]:
    """``(maps, key)`` flattened to ``like``'s batch, or ``(None, None)`` if absent.

    A batch that kept its measurement owns its maps through :func:`measurement_operands`:
    the loop pads the image and never the stored maps, so they are read on the acquisition
    grid and zero-padded into ``like``'s.
    """
    kept = measurement_operands(batch_data, like)
    if kept is not None:
        return kept.maps_like(like), "sensitivity_complex"
    for key in COIL_MAP_KEYS:
        maps = batch_tensor(batch_data, key)
        if maps is not None:
            return flatten_like(maps, like, name=key), key
    return None, None


def project_prediction(
    prediction: torch.Tensor, batch_data: Any, output_type: str
) -> tuple[torch.Tensor, str]:
    """``F P F^H`` on the k-space prediction, with the maps the batch carries.

    Returns the projected prediction and the batch key the maps came from, for
    the provenance line. Raises when the knob cannot do what it says: a
    projection silently skipped would leave the arm's PSNR describing the raw
    output while its config claims the projected one.
    """
    if output_type != "kspace":
        raise ValueError(
            "validation.scoring.coil_manifold_projection projects multi-coil k-space, "
            f"and this model's output_type is {output_type!r}."
        )
    maps, key = coil_maps(batch_data, prediction)
    if maps is None:
        raise ValueError(
            "validation.scoring.coil_manifold_projection is on but the validation "
            "batch carries no coil maps. Declare the `espirit_sensitivity` transform "
            "in data.processing.transforms."
        )
    return project_kspace_onto_manifold(prediction, maps), str(key)
