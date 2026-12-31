"""Pure arithmetic of a condition schedule: progress, shares, counts and one epoch's items."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["capped_shares", "draw_epoch", "largest_remainder", "progress_of"]


def progress_of(
    history: Sequence[Sequence[float]], window: int, min_progress: float
) -> list[float]:
    """Absolute least-squares slope of each cell's score over the last ``window`` passes."""
    n_cells = len(history[-1])
    recent = np.asarray(history[-window:], dtype=np.float64)
    if len(recent) < 2:
        return [0.0] * n_cells
    x = np.arange(len(recent), dtype=np.float64)
    x -= x.mean()
    slope = np.abs(x @ (recent - recent.mean(axis=0))) / (x @ x)
    return np.where(slope < min_progress, 0.0, slope).tolist()


def capped_shares(progress: Sequence[float], floor_share: float, cell_cap: float) -> np.ndarray:
    """Floor plus progress-proportional shares over the given cells, capped; uniform without progress."""
    p = np.asarray(progress, dtype=np.float64)
    k = len(p)
    uniform = np.full(k, 1.0 / k)
    if p.sum() <= 0.0:
        return uniform
    shares = floor_share * uniform + (1.0 - floor_share) * p / p.sum()
    cap = max(cell_cap, 1.0 / k)
    capped = np.zeros(k, dtype=bool)
    while (over := (~capped) & (shares > cap + 1e-12)).any():
        capped |= over
        shares[capped] = cap
        free = ~capped
        if not free.any():
            break
        rest, weight = 1.0 - cap * capped.sum(), shares[free].sum()
        shares[free] = shares[free] * rest / weight if weight > 0 else rest / free.sum()
    return shares


def largest_remainder(shares: np.ndarray, total: int, rng: np.random.Generator) -> np.ndarray:
    """Integer counts summing to ``total``; equal remainders are broken by ``rng``."""
    exact = shares * total
    counts = np.floor(exact + 1e-9).astype(np.int64)
    order = np.lexsort((rng.random(len(shares)), -np.round(exact - counts, 9)))
    counts[order[: total - counts.sum()]] += 1
    return counts


def draw_epoch(
    *,
    cells: Sequence[int],
    shares: np.ndarray,
    seen: dict[int, dict[int, None]],
    n_items: int,
    retention_share: float,
    train_patients: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """``((n_items, 2) (cell, patient), replayed count)``; fresh items go to ``cells`` by ``shares``."""
    replayed = round(retention_share * n_items) if seen else 0
    counts = largest_remainder(shares, n_items - replayed, rng)
    fresh_cells = np.repeat(np.asarray(cells, dtype=np.int64), counts)
    items = np.stack([fresh_cells, rng.integers(train_patients, size=len(fresh_cells))], axis=1)
    if replayed:
        records = {cell: list(patients) for cell, patients in sorted(seen.items())}
        picked = rng.choice(np.fromiter(records, dtype=np.int64), size=replayed)
        replay = [(c, records[c][int(rng.integers(len(records[c])))]) for c in picked.tolist()]
        items = np.concatenate([items, np.asarray(replay, dtype=np.int64)])
    return items[rng.permutation(len(items))], replayed
