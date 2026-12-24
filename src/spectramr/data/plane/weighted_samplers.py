"""``WeightedSampler`` and ``LabelSampler``: inverse-transform sampling over a probability map.

The admissible centres (the owner's cleared borders), the label probabilities and the cumulative
weights are built in Rust once per subject (``plane_weighted_cdf``, ``plane_label_probability``);
each patch is one stream draw (``plane_sample_cdf``). The admissible set is the owner's bit for
bit; the drawn centre follows the same distribution, not torch's stream. The numpy helpers the
API exposes (``process_probability_map``, ``get_random_index_ini``) are ``stage_common.volume_ops``'
over the plane's border and draw primitives.
"""

from __future__ import annotations

from collections.abc import Generator

import numpy as np
import torch

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.constants import LABEL, TYPE
from spectramr.data.plane.image import Image
from spectramr.data.plane.samplers import PatchSampler, UniformSampler
from spectramr.data.plane.subject import Subject
from spectramr.data.stage_common import volume_ops as ops


class WeightedSampler(PatchSampler):
    """Patch centres follow the (unnormalised) values of the ``probability_map`` image."""

    process_probability_map = ops.process_probability_map
    get_random_index_ini = ops.get_random_index_ini

    def __init__(self, patch_size, probability_map: str | None):
        super().__init__(patch_size)
        self.probability_map_name = probability_map
        self.cdf = None

    def _map(self, subject: Subject) -> torch.Tensor:
        return self.get_probability_map_image(subject).data

    def _generate_patches(
        self, subject: Subject, num_patches: int | None = None
    ) -> Generator[Subject]:
        size = self._size()
        cdf = native.plane_weighted_cdf(self._map(subject), size, str(self.probability_map_name))
        shape = [int(v) for v in subject.spatial_shape]
        left = num_patches if num_patches is not None else True
        while left:
            seed = draws.stream_seed(type(self).__name__, subject)
            centre = native.plane_sample_cdf(cdf, shape, seed)
            yield self.extract_patch(
                subject, [c - p // 2 for c, p in zip(centre, size, strict=True)]
            )
            if num_patches is not None:
                left -= 1

    def get_probability_map_image(self, subject: Subject) -> Image:
        if self.probability_map_name in subject:
            return subject.get_image(self.probability_map_name)
        raise KeyError(f'Image "{self.probability_map_name}" not found in subject: {subject}')

    def get_probability_map(self, subject: Subject) -> torch.Tensor:
        data = self._map(subject)
        if torch.any(data < 0):
            raise ValueError(
                f'Negative values found in probability map "{self.probability_map_name}"'
            )
        return data

    @staticmethod
    def clear_probability_borders(probability_map: np.ndarray, patch_size: np.ndarray) -> None:
        native.plane_clear_borders(probability_map, [int(v) for v in patch_size])

    @staticmethod
    def get_cumulative_distribution_function(probability_map: np.ndarray) -> np.ndarray:
        return native.plane_normalised_cdf(np.ascontiguousarray(probability_map, np.float64))

    @classmethod
    def sample_probability_map(cls, probability_map: np.ndarray, cdf: np.ndarray) -> np.ndarray:
        flat = np.ascontiguousarray(cdf, np.float64).ravel()
        seed = draws.stream_seed(cls.__name__, None)
        centre = native.plane_sample_cdf(flat, list(probability_map.shape), seed)
        if probability_map[tuple(centre)] <= 0:
            raise RuntimeError("Error retrieving probability in weighted sampler")
        return np.array(centre)


def _normalised(label_probabilities: dict[int, float]) -> list[tuple[int, float]]:
    """The owner's float32 normalisation (``torch.Tensor(p) / sum``), computed once."""
    probs = torch.Tensor(list(label_probabilities.values()))
    return list(zip(label_probabilities, (probs / probs.sum()).tolist(), strict=True))


class LabelSampler(WeightedSampler):
    """Patches centred on voxels of a label map, optionally balanced across labels."""

    def __init__(
        self,
        patch_size,
        label_name: str | None = None,
        label_probabilities: dict[int, float] | None = None,
    ):
        super().__init__(patch_size, probability_map=label_name)
        self.label_probabilities_dict = label_probabilities

    def get_probability_map_image(self, subject: Subject) -> Image:
        if self.probability_map_name is None:
            for image in subject.get_images(intensity_only=False):
                if image[TYPE] == LABEL:
                    return image
            raise RuntimeError(f"No label maps found in subject {subject}")
        return super().get_probability_map_image(subject)

    def get_probability_map(self, subject: Subject) -> torch.Tensor:
        label_map = self.get_probability_map_image(subject).data
        if self.label_probabilities_dict is None:
            return label_map.float() > 0
        return self.get_probabilities_from_label_map(
            label_map, self.label_probabilities_dict, self.patch_size
        )

    _map = get_probability_map

    @staticmethod
    def get_probabilities_from_label_map(
        label_map: torch.Tensor, label_probabilities_dict: dict[int, float], patch_size: np.ndarray
    ) -> torch.Tensor:
        size = [int(v) for v in patch_size]
        return native.plane_label_probability(
            label_map, _normalised(label_probabilities_dict), size
        )


#: The samplers a queue visit runs in Rust (exact classes: a subclass may draw differently).
STOCK_SAMPLERS = (UniformSampler, WeightedSampler, LabelSampler)


def require_stock_sampler(sampler: PatchSampler) -> None:
    """Refuse, by name, a queue sampler outside ``STOCK_SAMPLERS``."""
    cls = type(sampler)
    if cls not in STOCK_SAMPLERS:
        from spectramr.data.plane_spec.errors import PlaneRefused

        raise PlaneRefused(
            "sampler", cls.__qualname__, None,
            f"{cls.__module__}.{cls.__qualname__} is not a supported queue sampler; the plane "
            "queue samples only with spectramr.data.plane.UniformSampler, WeightedSampler or "
            "LabelSampler (those exact classes, not subclasses)",
        )  # fmt: skip
