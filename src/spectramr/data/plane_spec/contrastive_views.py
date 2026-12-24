"""The contrasts of a triplet and the views one item carries."""

from __future__ import annotations

import torch

# A literal on purpose: importing the contrast owner would pull io_strategies into the plane shell.
CONTRASTS = ("T1", "T2", "FLAIR")


class ContrastiveViews:
    """Which two co-registered contrasts of a slice form the positive pair, and their ids."""

    def __init__(self, contrast_map: dict[str, int], *, positive: str, deterministic: bool) -> None:
        if positive != "co_registered_subject":
            raise ValueError(
                f"positive_sampling {positive!r} needs an augmentation pair the triplet does "
                "not produce; m4raw_triplet supports 'co_registered_subject' only"
            )
        by_name = {k.upper(): v for k, v in contrast_map.items()}
        missing = [c for c in CONTRASTS if c not in by_name]
        if missing:
            raise ValueError(
                f"data.multi_contrast.contrast_map has no id for {missing}; "
                f"the triplet's contrasts are {list(CONTRASTS)}"
            )
        self.ids = torch.tensor([by_name[c] for c in CONTRASTS])
        self.deterministic = deterministic

    def pair(self, i: int) -> tuple[int, int]:
        """Two distinct series indices: random per item in training, a fixed rotation in validation."""
        n = len(CONTRASTS)
        if self.deterministic:
            a = i % n
            return a, (a + 1) % n
        a = int(torch.randint(n, ()).item())
        return a, (a + 1 + int(torch.randint(n - 1, ()).item())) % n
