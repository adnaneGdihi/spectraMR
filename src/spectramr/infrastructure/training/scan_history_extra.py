"""What some arms add to the history of an agent: the settings freed beyond timing and angle, the faults
the policy is told, which scan a redo would repeat, and the scans of earlier visits. SIMULATED data."""

from __future__ import annotations

from typing import Any

import torch

from .scan_fault_notes import read_columns
from .scan_history import HISTORY_EXTRAS, history_of
from .scan_redo import last_slots
from .scan_settings import PARAMS

__all__ = ["VisitHistory", "extra_width", "history_with_extras"]

_YEAR = 365.0


def _freed(env: Any) -> tuple[str, ...]:
    offers = getattr(env, "offers", None)
    return () if offers is None else offers.names[len(PARAMS) :]


def extra_width(env: Any, agent: Any) -> int:
    """Columns this arm has beyond ``HISTORY_EXTRAS``."""
    told = 0 if agent.faults is None else len(read_columns(agent.faults.read))
    return len(_freed(env)) + told + int(env.redo) + int(agent.visits is not None)


def _settings(env: Any, episode: Any, names: tuple[str, ...], n: int) -> list[list[list[float]]]:
    """``[B][n][names]``, 0 where the protocol leaves the library's own value."""
    out = []
    for slots in episode.slots:
        rows = []
        for _, name, _ in slots:
            protocol = env.menu.config.protocols[name]
            found = [
                env.slices.get(name) if k == "slice_mm" else getattr(protocol, k) for k in names
            ]
            rows.append([float(v or 0.0) for v in found])
        out.append(rows + [[0.0] * len(names)] * (n - len(rows)))
    return out


class VisitHistory:
    """The history rows of the visits before this one, each with the day it was taken."""

    def __init__(self, visits: int) -> None:
        self.visits = visits
        self.rows: torch.Tensor | None = None  #: [B, (visits - 1) * slots, D]

    def keep(
        self, turned: torch.Tensor, visit: list[int], day: torch.Tensor, now: torch.Tensor
    ) -> None:
        """The scans ``now`` ``[B, slots, D]`` of the patients ``turned``, who end ``visit``."""
        b, n, d = now.shape
        if self.rows is None:
            self.rows = now.new_zeros(b, (self.visits - 1) * n, d)
        now = now.clone()
        now[..., -2] = day[:, None] * now[..., -1]
        at = torch.tensor(visit, device=now.device)[:, None] == torch.arange(
            self.visits - 1, device=now.device
        )
        put = (at & turned[:, None]).repeat_interleave(n, dim=1)[..., None]
        self.rows = torch.where(put, now.repeat(1, self.visits - 1, 1), self.rows)

    def joined(self, now: torch.Tensor, day: torch.Tensor) -> torch.Tensor:
        """``now`` and the earlier rows, whose last-but-one entry becomes their age in years."""
        if self.rows is None:
            return torch.cat(
                [now, now.new_zeros(len(now), (self.visits - 1) * now.shape[1], now.shape[2])], 1
            )
        old = self.rows.clone()
        old[..., -2] = (day[:, None] - old[..., -2]) / _YEAR * old[..., -1]
        return torch.cat([now, old], dim=1)


def history_with_extras(
    env: Any, agent: Any, episode: Any, observation: dict[str, Any]
) -> torch.Tensor:
    """:func:`~.scan_history.history_of` with this arm's further columns before the last."""
    base = history_of(env, episode, observation)
    if not extra_width(env, agent):
        return base
    n, present = base.shape[1], base[..., -1:]
    columns = []
    if names := _freed(env):
        columns.append(base.new_tensor(_settings(env, episode, names, n)).log1p())
    if agent.faults is not None and agent.faults.read:
        columns.append(episode.notes[..., read_columns(agent.faults.read)].to(base))
    if env.redo:
        columns.append(base.new_tensor(last_slots(env, episode))[..., None])
    if agent.visits is not None:
        columns.append(torch.zeros_like(present))
    assert base.shape[-1] == 12 + HISTORY_EXTRAS + 1
    return torch.cat([base[..., :-1], *(c * present for c in columns), present], dim=-1)
