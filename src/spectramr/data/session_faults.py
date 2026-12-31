"""The faults a session file states, as the vectors of :mod:`spectramr.core.scan_faults`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from spectramr.core.scan_faults import FAULTS

__all__ = ["Faults", "faults_of"]


@dataclass(frozen=True)
class Faults:
    """What is wrong with the session, or with each contrast (rows). ``strength`` of a fault that is not
    ``known`` means nothing."""

    names: tuple[str, ...]
    strength: torch.Tensor
    known: torch.Tensor

    def __post_init__(self) -> None:
        if unknown := sorted(set(self.names) - set(FAULTS)):
            raise ValueError(f"faults {unknown} are not of {tuple(FAULTS)}")
        shape = tuple(self.strength.shape)
        fits = len(shape) in (1, 2) and shape[-1] == len(self.names) == len(set(self.names))
        if not self.names or not fits or tuple(self.known.shape) != shape:
            raise ValueError(f"faults need one strength and one known flag a name: {self.names}")

    def per_contrast(self, contrasts: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(strength, known)`` ``[contrasts, F]`` float32 in the order of ``FAULTS``."""
        if self.strength.ndim == 2 and len(self.strength) != contrasts:
            raise ValueError(f"faults of {len(self.strength)} contrasts in a file of {contrasts}")
        at = [list(FAULTS).index(name) for name in self.names]
        out = torch.zeros((2, contrasts, len(FAULTS)))
        out[1][:, at] = self.known.to(torch.float32)
        out[0][:, at] = torch.where(self.known.bool(), self.strength, 0.0).to(torch.float32)
        return out[0], out[1]


def faults_of(
    stated: Sequence[tuple[Faults | None, Sequence[str]]], wanted: Sequence[Sequence[str | None]]
) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
    """``(strength, known)`` ``[inputs, F]`` of each file. ``stated``: a file's faults and contrasts;
    ``wanted``: its contrast at each input. Unknown where a file does not say; None when none does."""
    if all(faults is None for faults, _ in stated):
        return None
    out = []
    for (faults, names), inputs in zip(stated, wanted, strict=True):
        strength, known = (torch.zeros((len(inputs), len(FAULTS))) for _ in range(2))
        if faults is not None:
            held = faults.per_contrast(len(names))
            for i, name in enumerate(inputs):
                if name is not None:
                    at = list(names).index(name)
                    strength[i], known[i] = held[0][at], held[1][at]
        out.append((strength, known))
    return out
