"""A made-up head in RAS mm: scalp, dark skull, brain and off-axis blobs that carry labels."""

import numpy as np


def grid_affine(size: tuple, spacing: float) -> np.ndarray:
    """The RAS affine of a grid centred on the origin."""
    affine = np.diag([spacing, spacing, spacing, 1.0])
    affine[:3, 3] = -spacing * (np.array(size) - 1) / 2
    return affine


def _spots() -> list:
    draw = np.random.default_rng(5)
    return [(draw.uniform(-1, 1, 3) * (38, 50, 42), draw.uniform(6, 14, 3)) for _ in range(24)]


def _points(size: tuple, affine: np.ndarray, moved: np.ndarray | None) -> np.ndarray:
    index = np.stack(np.meshgrid(*map(np.arange, size), indexing="ij"), -1)
    to_head = affine if moved is None else moved @ affine
    return index @ to_head[:3, :3].T + to_head[:3, 3]


def _inside(p: np.ndarray, centre, radii) -> np.ndarray:
    r = np.sqrt((((p - np.array(centre)) / np.array(radii)) ** 2).sum(-1))
    return 1 / (1 + np.exp(np.minimum((r - 1) / 0.015, 60)))


def structures(size: tuple, affine: np.ndarray, moved: np.ndarray | None = None) -> np.ndarray:
    p, out = _points(size, affine, moved), np.zeros(size, "int16")
    for i, (centre, radii) in enumerate(_spots()):
        out[_inside(p, centre, radii) > 0.5] = i + 1
    return out


def head(size: tuple, affine: np.ndarray, moved: np.ndarray | None = None) -> tuple:
    """``(image, brain)``; ``moved`` takes a point of the scan to the head."""
    p = _points(size, affine, moved)
    scalp, skull, brain = (
        _inside(p, (0, 0, 0), r) for r in ((74, 92, 80), (68, 86, 74), (60, 78, 66))
    )
    image = 0.9 * (scalp - skull) + 0.1 * (skull - brain) + 0.7 * brain
    for i, spot in enumerate(_spots()):
        image += (-0.35, 0.2)[i % 2] * _inside(p, *spot)
    noise = np.random.default_rng(0).normal(size=size) * 0.01
    return np.abs(image + noise).astype("float32"), (brain > 0.5).astype("uint8")


def dice(a: np.ndarray, b: np.ndarray) -> float:
    return 2.0 * np.logical_and(a, b).sum() / (np.sum(a) + np.sum(b))
