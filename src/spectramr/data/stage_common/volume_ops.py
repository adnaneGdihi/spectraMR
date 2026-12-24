"""Numeric helpers and methods the plane's volume classes share with the volumes twins: the compute
dtype, the gamma power, the bias-field polynomial, the queue's memory estimate and ``repr``, and the
weighted sampler's map normalisation. Methods take ``self`` and are bound on both classes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def compute_real(dtype: torch.dtype, operation: str) -> torch.dtype:
    """The real dtype ``operation`` computes data of ``dtype`` in; raises for a held-only dtype."""
    if dtype in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"{operation} computes in float32 or float64 and got {dtype}, a held precision. "
            "A loader chain lifts held data at its entry; called on its own, lift it first."
        )
    return torch.float64 if dtype == torch.float64 else torch.float32


def working(tensor: torch.Tensor, operation: str) -> torch.Tensor:
    """``tensor`` in the real precision ``operation`` computes in (see :func:`compute_real`)."""
    if tensor.is_complex():
        raise TypeError(
            f"{operation} is defined on real data and got {tensor.dtype}; "
            "take the magnitude or split real and imaginary parts first"
        )
    return tensor.to(compute_real(tensor.dtype, operation))


def complex_working(tensor: torch.Tensor, operation: str) -> torch.Tensor:
    """``tensor`` as complex in its compute precision: complex128 from float64, else complex64."""
    if tensor.is_complex():
        return tensor
    real = working(tensor, operation)
    return real.to(torch.complex128 if real.dtype == torch.float64 else torch.complex64)


def power(tensor: torch.Tensor, gamma) -> torch.Tensor:
    if tensor.min() < 0:
        return tensor.sign() * tensor.abs() ** gamma
    return tensor**gamma


def arguments_are_dict(self):
    coefficients_dict = isinstance(self.coefficients, dict)
    order_dict = isinstance(self.order, dict)
    if coefficients_dict != order_dict:
        raise ValueError("If one of the arguments is a dict, all must be")
    return coefficients_dict and order_dict


def generate_bias_field(data, order: int, coefficients: Sequence[float]) -> np.ndarray:
    shape = np.array(data.shape[1:])  # first axis is channels
    half_shape = shape / 2
    ranges = [np.arange(-n, n) + 0.5 for n in half_shape]
    for axis_range in ranges:
        axis_max = axis_range.max()
        if axis_max > 0:
            axis_range /= axis_max
    # Broadcast the three axes instead of building full meshes; torchio's x/y swap is
    # already in this (x, y, z) layout.
    x_axis, y_axis, z_axis = (
        ranges[0][:, None, None],
        ranges[1][None, :, None],
        ranges[2][None, None, :],
    )
    # The full-volume products and sums run in torch (float64, same operations in the same
    # order, so the same bits); the small per-axis powers and the exponential stay NumPy's.
    size = tuple(int(n) for n in shape)
    bias_field = torch.zeros(size, dtype=torch.float64)
    term = torch.empty(size, dtype=torch.float64)
    i = 0
    for x_order in range(order + 1):
        for y_order in range(order + 1 - x_order):
            for z_order in range(order + 1 - (x_order + y_order)):
                plane = coefficients[i] * x_axis**x_order * y_axis**y_order
                torch.mul(torch.from_numpy(plane), torch.from_numpy(z_axis**z_order), out=term)
                bias_field += term
                i += 1
    double = compute_real(data.dtype, "RandomBiasField") == torch.float64
    return np.exp(bias_field.numpy()).astype(np.float64 if double else np.float32)


NUM_SAMPLES = "num_samples"


def get_max_memory(self, subject=None) -> int:
    if subject is None:
        subject = self.subjects_dataset[0]
    channels = sum(len(image.data) for image in subject.get_images(intensity_only=False))
    voxels = int(self.sampler.patch_size.prod() * channels)
    return int(4 * voxels * self.max_length)


def get_max_memory_pretty(self, subject=None) -> str:
    size = float(self.get_max_memory(subject=subject))
    if size < 1024:
        return f"{int(size)} Byte" if size == 1 else f"{int(size)} Bytes"
    for unit in ("KiB", "MiB", "GiB", "TiB", "PiB", "EiB", "ZiB", "YiB"):
        size /= 1024
        if size < 1024 or unit == "YiB":
            return f"{size:.1f} {unit}"
    raise AssertionError("unreachable")


def queue_repr(self) -> str:
    parts = (
        f"max_length={self.max_length}",
        f"num_subjects={self.num_subjects}",
        f"num_patches={self.num_patches}",
        f"samples_per_volume={self.samples_per_volume}",
        f"iterations_per_epoch={self.iterations_per_epoch}",
    )
    return f"Queue({', '.join(parts)})"


def process_probability_map(self, probability_map: torch.Tensor, subject) -> np.ndarray:
    data = probability_map[0].numpy().astype(np.float64)  # float32 cdf can top out far below 1
    self.clear_probability_borders(data, self.patch_size)
    total = data.sum()
    if total == 0:
        half = tuple(int(n) // 2 for n in self.patch_size)
        raise RuntimeError(
            "Empty probability map found: voxels with positive probability might be near"
            f" the image border; try padding the volume by half the patch size {half}"
        )
    data /= total
    return data


def get_random_index_ini(self, probability_map: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    center = self.sample_probability_map(probability_map, cdf)
    return center - self.patch_size.astype(np.int64) // 2
