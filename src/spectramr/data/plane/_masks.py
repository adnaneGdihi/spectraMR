"""``Transform.get_mask_from_masking_method`` for the plane's ``LabelMap``.

A ``LabelMap`` mask is dispatched against the plane's class; the other branches call the
type-agnostic helpers through ``self``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from spectramr.data.plane.image import LabelMap
from spectramr.data.plane_spec.spatial_args import ANATOMICAL_AXES


def get_mask_from_masking_method(
    self, masking_method, subject, tensor: torch.Tensor, labels: Sequence[int] | None = None
) -> torch.Tensor:
    if masking_method is None:
        return self.ones(tensor)
    if self._is_mask_callable(masking_method):
        return masking_method(tensor)
    if type(masking_method) is str:
        label_map = subject.get(masking_method)
        if isinstance(label_map, LabelMap):
            if labels is None:
                return label_map.data.bool()
            volumes = [label_map.data == label for label in labels]
            return torch.stack(volumes).sum(0).bool()
        possible_axis = masking_method.capitalize()
        if possible_axis in ANATOMICAL_AXES:
            return self.get_mask_from_anatomical_label(possible_axis, tensor)
    elif isinstance(masking_method, int):
        return self.get_mask_from_bounds(masking_method, tensor)
    elif isinstance(masking_method, (tuple, list)) and all(
        isinstance(number, (int, np.integer)) for number in masking_method
    ):
        return self.get_mask_from_bounds([int(number) for number in masking_method], tensor)
    first_anat_axes = tuple(s[0] for s in ANATOMICAL_AXES)
    raise ValueError(
        "Masking method must be one of:\n"
        " 1) A callable object, such as a function\n"
        " 2) The name of a label map in the subject"
        f" ({subject.get_images_names()})\n"
        f" 3) An anatomical label {ANATOMICAL_AXES + first_anat_axes}\n"
        " 4) A bounds parameter"
        " (int, tuple of 3 ints, or tuple of 6 ints)\n"
        f' The passed value, "{masking_method}",'
        f' of type "{type(masking_method)}", is not valid'
    )
