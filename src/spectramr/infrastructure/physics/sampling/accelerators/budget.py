"""Exact sample-budget top-up and centre patch on a mask tensor."""

import math

import torch


def _apply_center_patch(
    mask: torch.Tensor,
    center_fraction: float,
) -> int:
    _, height, width = mask.shape
    fraction = max(0.0, min(center_fraction, 0.5))
    if fraction <= 0.0:
        center_row = height // 2
        center_col = width // 2
        mask[:, center_row, center_col] = True
        return 1

    side_scale = math.sqrt(fraction)
    center_h = max(1, int(round(height * side_scale)))  # noqa: RUF046
    center_w = max(1, int(round(width * side_scale)))  # noqa: RUF046
    center_h = min(center_h, height)
    center_w = min(center_w, width)

    start_h = max(0, (height - center_h) // 2)
    start_w = max(0, (width - center_w) // 2)
    end_h = min(height, start_h + center_h)
    end_w = min(width, start_w + center_w)
    mask[:, start_h:end_h, start_w:end_w] = True
    count = (end_h - start_h) * (end_w - start_w)

    center_row = height // 2
    center_col = width // 2
    if not mask[0, center_row, center_col]:
        mask[:, center_row, center_col] = True
        count += 1
    return count


def _ensure_sample_budget(
    self,
    mask: torch.Tensor,
    desired_samples: int,
) -> None:
    """Enforce exact sample budget using nested-safe priority ranking.

    Uses a fixed global priority ranking over ALL indices
    (not just sampled/unsampled) so that additions always pick the
    highest-priority unsampled items and removals always drop the
    lowest-priority sampled items. This ensures monotonic budgets
    across timesteps, preserving M_{t+1} ⊂ M_t.
    """
    # Geometric trajectories and the partial-Fourier block define their own
    # support; topping them up would place samples off-trajectory.
    if not self.enforces_sample_budget:
        return

    if desired_samples <= 0:
        return

    _, height, width = mask.shape
    total_points = height * width
    desired_samples = max(0, min(desired_samples, total_points))
    current_samples = int(torch.sum(mask[0]).item())
    sample_diff = desired_samples - current_samples

    if sample_diff == 0:
        return

    # Fixed permutation for budget adjustment keeps the nesting stable.
    budget_seed = (self.seed if self.seed is not None else 0) + 12345

    # Point-based budget adjustment (non-geometric, non-line-based)
    # Generate a fixed global priority ranking over ALL points.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(budget_seed)
    global_point_priority = torch.randperm(total_points, generator=gen).to(mask.device)

    if sample_diff > 0:
        flat = mask[0].view(-1)
        # Filter to unsampled points in priority order
        unsampled_mask = ~flat[global_point_priority]
        unsampled_in_priority = global_point_priority[unsampled_mask]

        if unsampled_in_priority.numel() == 0:
            return

        count = min(sample_diff, unsampled_in_priority.numel())
        selected = unsampled_in_priority[:count]

        rows = selected // width
        cols = selected % width
        mask[:, rows, cols] = True

    elif sample_diff < 0:
        num_to_remove = -sample_diff
        flat = mask[0].view(-1)
        # Filter to sampled points in priority order
        sampled_mask = flat[global_point_priority]
        sampled_in_priority = global_point_priority[sampled_mask]

        if sampled_in_priority.numel() <= num_to_remove:
            return

        # Remove from the END (lowest priority)
        selected_to_remove = sampled_in_priority[-num_to_remove:]
        rows = selected_to_remove // width
        cols = selected_to_remove % width
        mask[:, rows, cols] = False

    # Always ensure the k-space center remains sampled
    center_row = height // 2
    center_col = width // 2
    if height > 0 and width > 0:
        mask[:, center_row, center_col] = True
