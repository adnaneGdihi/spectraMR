"""The per-item seed of a PDE split."""

from __future__ import annotations

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import derive_seed

__all__ = ["pde_sample_seed"]


def pde_sample_seed(run_seed: int, problem: str, split: str, idx: int) -> int:
    """The seed of item ``idx`` of ``problem``'s ``split``: ``derive_seed(run_seed, "data_sample",
    ("pde_synthetic|<problem>|<split>|<idx>",))``, the item seed spectramr_io derives."""
    token = f"pde_synthetic|{problem}|{split}|{int(idx)}"
    return derive_seed(int(run_seed), SeedStream.DATA_SAMPLE, (token,))
