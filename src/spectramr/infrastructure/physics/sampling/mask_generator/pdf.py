"""Sampling densities along a phase-encode axis."""

import numpy as np


def get_variable_density_pdf(
    num_lines: int,
    density_power: float = 2.0,
) -> np.ndarray:
    """Generate variable density PDF (polynomial decay).

    Args:
        num_lines: Number of lines
        density_power: Power of decay (higher = more center focused)

    Returns:
        Probability density array (sum=1)
    """
    # Distance from center (normalized [0, 1])
    # We want 0 at center, 1 at edges
    indices = np.arange(num_lines)
    center = num_lines // 2
    distance = np.abs(indices - center) / center

    # Probability weight
    # p(y) ~ (1 - |y|)^p  where y is normalized distance
    # Wait, if distance is 0 (center), weight is 1. If distance is 1 (edge), weight is 0.
    # This matches (1-distance)**power

    weights = (1 - distance) ** density_power

    # Normalize
    if weights.sum() > 0:
        return weights / weights.sum()
    return np.ones_like(weights) / len(weights)
