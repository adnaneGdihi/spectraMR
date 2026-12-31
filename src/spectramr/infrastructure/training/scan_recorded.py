"""An episode over what was measured of one person: the menu rows that name one of the person's
contrasts, each taken once. No tissue truth exists, and no other scan can be had."""

from __future__ import annotations

from typing import Any

import torch

from .scan_environment import ScanEnvironment
from .scan_episode import Episode, Patient, batch_of, per_patient

__all__ = ["RecordedEnvironment"]


class RecordedEnvironment(ScanEnvironment):
    """``item`` is a :class:`~spectramr.data.plane.datasets.real_sessions.RealSessionDataset`
    item; ``contrasts`` its contrast names in order; ``rows`` menu row to contrast name. A row
    costs the menu's simulated scan time (the measured files hold none)."""

    recorded = True  #: scores() reads no truth

    def __init__(
        self, base: ScanEnvironment, item: dict[str, Any], contrasts: list[str],
        rows: dict[str, str], preset: str,
    ) -> None:  # fmt: skip
        self.menu, self.device, self.preset = base.menu, base.device, preset
        names = self.menu.names
        if missing := sorted({rows[n] for n in rows} - set(contrasts)):
            raise ValueError(f"the person has no contrast {missing}; it has {contrasts}")
        if names[self.menu.localiser] not in rows:
            raise ValueError(f"no contrast stands for the localiser {names[self.menu.localiser]!r}")
        #: Menu row index to the index of the person's contrast.
        self.of = {i: contrasts.index(rows[n]) for i, n in enumerate(names) if n in rows}
        scale = item["scale"].to(self.device)
        self.kspace = item["contrast_kspace"].to(self.device) * scale
        self.mask = item["contrast_mask"].to(self.device)
        self.coils = item["sensitivity_complex"].to(self.device)
        self.vectors = item["acquisition_vector"].to(self.device).clone()
        self.vectors[:, 10] *= scale  # the noise, before this item's scale
        self.table = item["acquisition_params"]
        if self.kspace.shape[-2] != self.kspace.shape[-1]:
            raise ValueError(f"a square matrix is needed, got {tuple(self.kspace.shape[-2:])}")

    def reset(self, patients: list[Patient], presets: list[str | None]) -> Episode:
        _, coils, n, _ = self.kspace.shape
        rows = len(self.menu.names)
        episode = Episode.empty(
            patients, [self.preset], [True], contrasts=rows, rows=rows, coils=coils, n=n,
            device=self.device,
        )  # fmt: skip
        episode.coils[0] = self.coils
        self._take(episode, 0, self.menu.localiser)
        return episode

    def _take(self, episode: Episode, b: int, row: int) -> None:
        at = self.of[row]
        episode.kspace[b, row] = self.kspace[at]
        episode.mask[b, row] = self.mask[at]
        episode.noise[b, row] = self.vectors[at, 10]
        episode.averages[b, row] = 1
        episode.takes[b][row] += 1
        episode.used[b] += self.menu.seconds[self.preset, row]

    def scans_of(self, episode: Episode) -> list[list[tuple[str, float]]]:
        """The family is that of the person's own scan, which the menu row only stands for."""
        own = {i: self.table[c].get("family") for i, c in self.of.items()}
        return [
            [(own.get(i) or family, spent) for i, (family, spent) in enumerate(row)]
            for row in super().scans_of(episode)
        ]

    def _fits(self, episode: Episode, b: int, i: int) -> bool:
        return i in self.of and not episode.takes[b][i] and super()._fits(episode, b, i)

    def observe(self, episode: Episode) -> dict[str, Any]:
        at = [self.of.get(i, self.of[self.menu.localiser]) for i in range(len(self.menu.names))]

        def vectors(b: int, noise: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            out = self.vectors[at].clone()
            out[:, 10] = noise / scale
            return out

        def table(count: torch.Tensor) -> list[dict[str, Any]]:
            return [
                {**per_patient(self.table[c], len(count)), "averages": count[:, i]}
                for i, c in enumerate(at)
            ]

        return batch_of(episode, len(at), vectors, table)
