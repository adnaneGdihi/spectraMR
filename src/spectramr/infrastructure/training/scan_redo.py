"""Taking the last scan again (``scan_agent.redo``): its samples are discarded, its time is not.
The state names that scan and its cost."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch

__all__ = [
    "LastTake", "can_redo", "keep_last", "last_slots", "redo", "redo_columns", "redo_width",
]  # fmt: skip


class LastTake(NamedTuple):
    slot: int
    seconds: float
    kspace: torch.Tensor  #: the slot before the scan
    averages: torch.Tensor
    note: torch.Tensor
    again: Callable[[], None]


def keep_last(
    env: Any, episode: Any, b: int, slot: int, seconds: float, again: Callable[[], None]
) -> None:
    """Call before a scan is added to ``slot``."""
    if env.redo:
        held = (x[b, slot].clone() for x in (episode.kspace, episode.averages, episode.notes))
        episode.last[b] = LastTake(slot, seconds, *held, again)


def can_redo(env: Any, episode: Any, b: int) -> bool:
    """Its SAR and its place after a contrast agent were allowed when it was taken, and still are."""
    last = episode.last[b]
    return (
        env.redo
        and last is not None
        and episode.used[b] + last.seconds <= env.menu.limits.budget_s + 1e-6
        and (env.max_scans is None or sum(episode.takes[b]) < env.max_scans)
    )


def redo(episode: Any, b: int) -> None:
    last = episode.last[b]
    episode.kspace[b, last.slot] = last.kspace
    episode.averages[b, last.slot] = last.averages
    episode.notes[b, last.slot] = last.note
    if episode.slots:
        key = episode.slots[b][last.slot][0]
        episode.thrown[b][key] = episode.thrown[b].get(key, 0) + 1
    episode.redone[b] += 1
    last.again()


def redo_width(env: Any) -> int:
    """Length of a row of :func:`redo_columns`."""
    return len(env.choices) + 1 if env.redo else 0


def _open(episode: Any) -> list[LastTake | None]:
    """The last scan of each patient; None once the visit is over, when nothing can be taken again."""
    return [None if done else last for last, done in zip(episode.last, episode.done, strict=True)]


def redo_columns(env: Any, episode: Any) -> list[list[float]]:
    """Per patient, 1 at the menu row or family of the last scan (none for a localiser of a family the
    policy does not play), then its share of the time budget."""
    had = env.scans_of(episode) if episode.slots else None
    out = []
    for b, last in enumerate(_open(episode)):
        row = [0.0] * redo_width(env)
        if last is not None:
            kind = env.choices[last.slot] if had is None else had[b][last.slot][0]
            row[:-1] = [float(kind == name) for name in env.choices]
            row[-1] = last.seconds / env.menu.limits.budget_s
        out.append(row)
    return out


def last_slots(env: Any, episode: Any) -> list[list[float]]:
    """``[B][history_slots]``: 1 at the contrast of the last scan."""
    return [
        [float(last is not None and last.slot == i) for i in range(env.history_slots)]
        for last in _open(episode)
    ]
