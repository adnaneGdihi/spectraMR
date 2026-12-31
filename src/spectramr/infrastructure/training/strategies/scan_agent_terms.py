"""What a step of a scan episode is worth (``scan_agent.reward``, ``visits``, ``faults``): the level of the
estimate, whose fall is the reward, and how much better it explains the k-space in hand."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from spectramr.core.scan_faults import FAULT_NAMES
from spectramr.infrastructure.training.scan_fault_notes import error_faults
from spectramr.infrastructure.training.scan_history_extra import history_with_extras

from .multi_param_replay import replay_errors
from .multi_param_terms import require
from .scan_agent_state import MAPS, Graded, grade, mapped, where_images_show
from .scan_agent_visits import Carried

__all__ = ["EpisodeTerms", "Level", "fault_error", "kspace_error"]


class Level(NamedTuple):
    """``value`` is what the reward falls by; ``change``: the part of it owed to the visit before."""

    value: torch.Tensor
    change: torch.Tensor | None
    graded: Graded


def fault_error(maps: dict, episode: Any, names: list[str]) -> torch.Tensor:
    """``[B]``: mean absolute error of the estimated strengths of ``names``, both encoded."""
    at = [FAULT_NAMES.index(n) for n in names]
    return (maps["faults"].float() - error_faults(episode.notes))[:, at].abs().mean(1)


def kspace_error(env: Any, maps: dict, observation: dict, episode: Any) -> torch.Tensor:
    """``[B]``: mean over the scans had of the relative difference between their k-space and that of
    the signal formulas of ``maps``. No truth is read."""
    present, rows = observation["present"], observation["acquisition_params"]
    picked, no_ti = list(range(present.shape[1])), torch.zeros(len(present))
    # A row without an inversion has no TI_ms.
    table = [(r["TR_ms"], r["TE_ms"], r.get("TI_ms", no_ti), r["b_s_per_mm2"]) for r in rows]
    params = torch.stack([torch.stack(row, 1) for row in table], 1).to(present)
    had = env.scans_of(episode)
    kinds = sorted({family for row in had for family, _ in row})
    total = present.new_zeros(present.shape)
    for kind in kinds:  # a slot's family may differ between patients
        of = [[f == kind for f, _ in row] + [False] * (len(picked) - len(row)) for row in had]
        error = replay_errors(maps, observation, ((kind,) * len(picked), params, picked))
        total = torch.where(torch.tensor(of, device=present.device), error, total)
    return (total * present).sum(1) / present.sum(1).clamp_min(1.0)


class EpisodeTerms:
    """The terms of one batch of episodes; it follows the patients through their visits."""

    def __init__(self, objective: Any, episode: Any) -> None:
        self.objective, self.episode, self.env = objective, episode, objective.env
        self.reward, self.faults = objective.agent.reward, objective.agent.faults
        several = objective.agent.visits is not None
        self.carried = Carried(objective, episode) if several else None
        self.first: dict[str, torch.Tensor] = {}  #: maps after the localiser of the current visit
        self.shown: torch.Tensor | None = None  #: [B, 1, H, W] the object in a visit's first images
        self.seen = [False] * len(episode.chosen)
        self.rounds = self.env.longest_episode * (self.carried.count if self.carried else 1)

    def look(self, observation: dict | None = None) -> None:
        """Fix the object of the patients whose first images of a visit are in, for a reward without
        truth: one region for the visit, so no step is rewarded for moving it."""
        new = [c and not s for c, s in zip(self.episode.chosen, self.seen, strict=True)]
        unneeded = self.shown is not None or observation is None
        if not self.reward.truth_free or (unneeded and not any(new)):
            return
        shown = where_images_show(observation or self.env.observe(self.episode))
        now = torch.tensor(new, device=shown.device)[:, None, None, None]
        self.shown = torch.where(now, shown, 0.0 if self.shown is None else self.shown)
        self.seen = list(self.episode.chosen)

    def level(self, maps: dict, observation: dict) -> Level:
        self.look(observation)
        graded = grade(self.objective, maps, self.episode, observation, self.shown)
        weigh = self.reward
        value = weigh.error_weight * graded.error + weigh.uncertainty_weight * graded.unsure
        if self.faults is not None and self.faults.reward_weight:
            wrong = fault_error(maps, self.episode, self.faults.estimate)
            value = value + self.faults.reward_weight * wrong
        change = None
        if self.carried is not None:
            error, std = self.carried.change(graded)
            self.change_error = error
            known = weigh.error_weight * error + weigh.uncertainty_weight * std
            change = self.objective.agent.visits.change_weight * known
            value = value + change
        return Level(value, change, graded)

    def gain(self, before: dict, had: dict, after: dict, observation: dict) -> Any:
        """What the maps ``after`` a scan explain of all scans, beyond the maps ``before`` it, which were
        read from the observation ``had``. 0 where the arm does not weigh it, and for a scan averaged or
        taken again: only the new maps were fitted to its noise, so they would win without being better."""
        if not self.reward.kspace_weight:
            return 0.0
        new = observation["present"].sum(1) > had["present"].sum(1)
        factor = (had["scale"] / observation["scale"])[:, None, None, None]
        old = {k: before[k] for k in ("t1_ms", "t2_ms", "adc") if k in before}
        old["pd"] = require(before, "pd") * factor
        errors = [kspace_error(self.env, m, observation, self.episode) for m in (old, after)]
        return self.reward.kspace_weight * (errors[0] - errors[1]) * new

    def next_visit(
        self, maps: dict, observation: dict, level: Level
    ) -> tuple[torch.Tensor, list[bool], dict, dict, Level] | None:
        """Bring back the patients whose visit is over: ``(owed [B], who came back, observation, maps,
        level)`` after their localiser; None when nobody has another visit now. ``owed`` is how badly the
        change is known at the start of the new visit, which the visit before is answerable for."""
        if self.carried is None:
            return None
        ended = self.carried.ended()
        if not self.objective.on_any_rank(any(ended)):
            return None
        turned = torch.tensor(ended, device=level.value.device)
        self._score(level, turned)
        history = turned.new_zeros(0)
        if self.objective.agent.state == "settings":
            agent = self.objective.agent
            history = history_with_extras(self.env, agent, self.episode, observation)
        self.carried.turn(ended, maps, observation, level.graded, history)
        self.seen = [s and not e for s, e in zip(self.seen, ended, strict=True)]
        observation = self.env.observe(self.episode)
        maps = mapped(self.objective, observation)
        # The tissue maps alone: an output per contrast has as many as the visit has slots.
        kept = [k for n in MAPS for k in (n, f"{n}_ms") if k in maps]
        here = turned[:, None, None, None]
        self.first = {k: torch.where(here, maps[k], self.first[k]) for k in kept}
        level = self.level(maps, observation)
        return level.change * turned, ended, observation, maps, level

    def _score(self, level: Level, over: torch.Tensor) -> None:
        graded = level.graded
        self.carried.score({"error": graded.error, "uncertainty": graded.unsure}, over)
        later = over & (torch.tensor(self.carried.visit, device=over.device) > 0)
        self.carried.score({"change_error": self.change_error}, later)

    def close(self, maps: dict, observation: dict, level: Level) -> tuple[Any, Any, dict]:
        """``(error, uncertainty, further values)`` ``[B, ...]`` of the whole episodes: means over the
        visits, sums of time and scans."""
        episode, graded = self.episode, level.graded
        like = graded.error
        found = {"seconds": like.new_tensor(episode.used), "takes": like.new_tensor(episode.takes)}
        error, unsure = graded.error, graded.unsure
        if self.carried is not None:
            sums, count = self.carried.sums, self.carried.count
            self._score(level, torch.ones_like(like, dtype=torch.bool))
            error, unsure = sums["error"] / count, sums["uncertainty"] / count
            found = {k: v + sums[k] for k, v in found.items()}
            found["change_error"] = sums["change_error"] / (count - 1)
        if self.reward.kspace_weight:
            found["kspace_error"] = kspace_error(self.env, maps, observation, episode)
        if self.faults is not None and self.faults.reward_weight:
            found["fault_error"] = fault_error(maps, episode, self.faults.estimate)
        if self.objective.agent.redo:
            found["redos"] = like.new_tensor(episode.redone)
        return error, unsure, found
