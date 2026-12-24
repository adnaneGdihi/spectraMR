"""Frozen copy of the torch/NumPy static line-mask generators removed by the move to spectramr_io.masks, kept as the characterization reference."""

import numpy as np
import torch


def _generate_cartesian_peripheral(
    self,
    shape: tuple[int, ...],
    acceleration_factor: float,
    center_skip_fraction: float = 0.08,
    **kwargs,
) -> torch.Tensor:
    if len(shape) == 3:
        _, H, W = shape
    else:
        H, W = shape
    mask_1d = torch.zeros(H, dtype=torch.float32)
    center_lines = max(1, round(center_skip_fraction * H))
    center_start = (H - center_lines) // 2
    center_end = center_start + center_lines
    peripheral_idx = [i for i in range(H) if not center_start <= i < center_end]
    step = max(1, round(acceleration_factor))
    for j, idx in enumerate(peripheral_idx):
        if j % step == 0:
            mask_1d[idx] = 1.0
    mask_2d = mask_1d.view(H, 1).expand(H, W).clone()
    if len(shape) == 3:
        return mask_2d.unsqueeze(0).expand(shape).clone()
    return mask_2d


def _generate_cartesian_line_mask(
    self, shape: tuple[int, ...], acceleration_factor: float, **kwargs
) -> torch.Tensor:
    if len(shape) == 3:
        height, width = (shape[1], shape[2])
    else:
        height, width = (shape[0], shape[1])
    num_lines = height
    center_fraction = kwargs.get("center_fraction", 0.08)
    num_low_freq = int(num_lines * center_fraction)
    if num_low_freq % 2 != 0:
        num_low_freq += 1
    center_start = (num_lines - num_low_freq) // 2
    center_end = center_start + num_low_freq
    total_budget = int(num_lines / acceleration_factor)
    remaining_budget = max(0, total_budget - num_low_freq)
    outer_indices = np.concatenate([np.arange(0, center_start), np.arange(center_end, num_lines)])
    norm_dist = np.abs(np.linspace(-1, 1, num_lines))
    decay_power = kwargs.get("decay_power", 2.0)
    pdf = (1 - norm_dist) ** decay_power
    outer_probs = pdf[outer_indices]
    if outer_probs.sum() > 0:
        outer_probs /= outer_probs.sum()
    else:
        outer_probs = np.ones_like(outer_probs) / len(outer_probs)
    seed = self.seed if self.seed is not None else kwargs.get("seed", 42)
    rng = np.random.RandomState(seed)
    n_selectable = int((outer_probs > 0).sum())
    if remaining_budget >= len(outer_indices):
        selected_indices = outer_indices
    else:
        selected_indices = rng.choice(
            outer_indices, size=min(remaining_budget, n_selectable), replace=False, p=outer_probs
        )
    mask_lines = np.zeros(height, dtype=np.float32)
    mask_lines[center_start:center_end] = 1.0
    mask_lines[selected_indices] = 1.0
    mask = torch.from_numpy(mask_lines).view(-1, 1).repeat(1, width)
    return mask


def _generate_equispaced(
    self, shape: tuple[int, ...], acceleration_factor: float, **kwargs
) -> torch.Tensor:
    if len(shape) == 3:
        height, width = (shape[1], shape[2])
    else:
        height, width = (shape[0], shape[1])
    center_fraction = kwargs.get("center_fraction", 0.08)
    num_lines = height
    num_low_freq = int(num_lines * center_fraction)
    center_start = (num_lines - num_low_freq) // 2
    center_end = center_start + num_low_freq
    mask = torch.zeros(height, width, dtype=torch.float32)
    mask[center_start:center_end, :] = 1.0
    spacing = max(1, round(acceleration_factor))
    mask[::spacing, :] = 1.0
    mask[center_start:center_end, :] = 1.0
    return mask


def _generate_gaussian(
    self, shape: tuple[int, ...], acceleration_factor: float, **kwargs
) -> torch.Tensor:
    if len(shape) == 3:
        height, width = (shape[1], shape[2])
    else:
        height, width = (shape[0], shape[1])
    center_fraction = kwargs.get("center_fraction", 0.08)
    std_scale = kwargs.get("std_scale", 2.5)
    num_lines = height
    num_low_freq = int(num_lines * center_fraction)
    center_start = (num_lines - num_low_freq) // 2
    center_end = center_start + num_low_freq
    total_budget = int(num_lines / acceleration_factor)
    remaining_budget = max(0, total_budget - num_low_freq)
    pdf = self.get_gaussian_pdf(num_lines, std_scale)
    outer_indices = np.concatenate([np.arange(0, center_start), np.arange(center_end, num_lines)])
    probs = pdf[outer_indices]
    probs = probs / probs.sum() if probs.sum() > 0 else np.ones_like(probs) / len(probs)
    seed = self.seed if self.seed is not None else kwargs.get("seed", 42)
    rng = np.random.RandomState(seed)
    selected_indices = rng.choice(
        outer_indices, size=min(remaining_budget, len(outer_indices)), replace=False, p=probs
    )
    mask = torch.zeros(height, width, dtype=torch.float32)
    mask[center_start:center_end, :] = 1.0
    mask[selected_indices, :] = 1.0
    return mask


def _generate_random(
    self, shape: tuple[int, ...], acceleration_factor: float, **kwargs
) -> torch.Tensor:
    if len(shape) == 3:
        height, width = (shape[1], shape[2])
    else:
        height, width = (shape[0], shape[1])
    center_fraction = kwargs.get("center_fraction", 0.08)
    min_gap: int = kwargs.get("min_gap", 2)
    num_lines = height
    num_low_freq = int(num_lines * center_fraction)
    center_start = (num_lines - num_low_freq) // 2
    center_end = center_start + num_low_freq
    total_budget = int(num_lines / acceleration_factor)
    remaining_budget = max(0, total_budget - num_low_freq)
    outer_indices = np.concatenate([np.arange(0, center_start), np.arange(center_end, num_lines)])
    seed = self.seed if self.seed is not None else kwargs.get("seed", 42)
    rng = np.random.RandomState(seed)
    shuffled = outer_indices.copy()
    rng.shuffle(shuffled)
    selected: list[int] = []
    for idx in shuffled:
        if len(selected) >= remaining_budget:
            break
        if all(abs(int(idx) - int(s)) >= min_gap for s in selected):
            selected.append(int(idx))
    if len(selected) < remaining_budget:
        remaining = set(outer_indices.tolist()) - set(selected)
        extra = rng.choice(
            list(remaining),
            size=min(remaining_budget - len(selected), len(remaining)),
            replace=False,
        )
        selected.extend(extra.tolist())
    selected_indices = np.array(selected, dtype=np.intp)
    mask = torch.zeros(height, width, dtype=torch.float32)
    mask[center_start:center_end, :] = 1.0
    if len(selected_indices) > 0:
        mask[selected_indices, :] = 1.0
    return mask


def _generate_variable_density(
    self, shape: tuple[int, ...], acceleration_factor: float, **kwargs
) -> torch.Tensor:
    if len(shape) == 2:
        height, width = shape
    elif len(shape) == 3:
        height, width, _ = shape
    else:
        raise ValueError(f"Unsupported shape: {shape}")
    center_fraction = kwargs.get("center_fraction", 0.1)
    density_power = kwargs.get("density_power", 1.5)
    mask = torch.zeros(height, width, dtype=torch.float32)
    center_size = int(height * center_fraction)
    center_start = height // 2 - center_size // 2
    center_end = center_start + center_size
    mask[center_start:center_end, :] = 1.0
    total_lines = height
    target_lines = int(total_lines / acceleration_factor)
    lines_sampled_so_far = center_end - center_start
    lines_needed = max(0, target_lines - lines_sampled_so_far)
    if lines_needed > 0:
        pdf = self.get_variable_density_pdf(height, density_power)
        selection_mask = np.ones(height, dtype=bool)
        selection_mask[center_start:center_end] = False
        outer_indices = np.where(selection_mask)[0]
        probs = pdf[outer_indices]
        probs = probs / probs.sum() if probs.sum() > 0 else np.ones_like(probs) / len(probs)
        seed = self.seed if self.seed is not None else kwargs.get("seed", 42)
        rng = np.random.RandomState(seed)
        selected_indices = rng.choice(
            outer_indices, size=min(lines_needed, len(outer_indices)), replace=False, p=probs
        )
        mask[selected_indices, :] = 1.0
    if mask.sum() == 0:
        mask[height // 2, :] = 1.0
    return mask


def get_gaussian_pdf(num_lines: int, std_scale: float = 4.0) -> np.ndarray:
    x = np.linspace(-1, 1, num_lines)
    sigma = 1.0 / std_scale
    pdf = np.exp(-(x**2) / (2 * sigma**2))
    if pdf.sum() > 0:
        return pdf / pdf.sum()
    return np.ones_like(pdf) / len(pdf)


def get_variable_density_pdf(num_lines: int, density_power: float = 2.0) -> np.ndarray:
    indices = np.arange(num_lines)
    center = num_lines // 2
    distance = np.abs(indices - center) / center
    weights = (1 - distance) ** density_power
    if weights.sum() > 0:
        return weights / weights.sum()
    return np.ones_like(weights) / len(weights)


class TorchLineMasks:
    def __init__(self, seed=None):
        self.seed = seed

    get_gaussian_pdf = staticmethod(get_gaussian_pdf)
    get_variable_density_pdf = staticmethod(get_variable_density_pdf)
    generate_cartesian = _generate_cartesian_line_mask
    generate_peripheral = _generate_cartesian_peripheral
    generate_equispaced = _generate_equispaced
    generate_gaussian = _generate_gaussian
    generate_random = _generate_random
    generate_variable_density = _generate_variable_density
