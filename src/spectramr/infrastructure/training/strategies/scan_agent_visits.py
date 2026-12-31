"""What a scan policy carries from one visit of a patient to the next, and how well the change between
the two is known. The score reads the true maps of the simulation; the state does not."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from spectramr.core.metrics.registry import shared_metric
from spectramr.infrastructure.training.scan_history_extra import VisitHistory
from spectramr.infrastructure.training.scan_visits import begin_next

from .multi_param_acquisition import log_var_of
from .multi_param_terms import log_of, require

__all__ = ["VISIT_PLANES", "Carried"]

_MAPS = ("t1", "t2", "pd", "adc")
#: Log maps and log variances of the visit before, the days since, the share of the visits had.
VISIT_PLANES = 2 * len(_MAPS) + 2


class Carried:
    """One batch of episodes: the end of each patient's last visit."""

    def __init__(self, objective: Any, episode: Any) -> None:
        self.objective, self.episode = objective, episode
        self.env, self.visits = objective.env, objective.env.visits
        self.count = self.visits.count
        self.history = VisitHistory(self.count)
        self.held: dict[str, torch.Tensor] = {}
        self.sums: dict[str, torch.Tensor] = {}
        self._days()

    def _days(self) -> None:
        self.visit = [p[3] for p in self.episode.patients]
        self.day = torch.tensor(
            [float(self.visits.day(p)) for p in self.episode.patients], device=self.env.device
        )

    def _estimate(self, maps: dict, observation: dict) -> dict[str, torch.Tensor]:
        """The state's own maps; PD on the scanner's scale, which the visits share."""
        logs = [log_of(require(maps, n), n) for n in _MAPS]
        logs[_MAPS.index("pd")] = logs[_MAPS.index("pd")] + _log_scale(observation)
        spread = [log_var_of(maps, n) for n in _MAPS]
        spread = [torch.zeros_like(logs[0]) if v is None else v for v in spread]
        return {"logs": torch.cat(logs, 1), "spread": torch.cat(spread, 1), "day": self.day}

    def change(self, graded: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """``(error, standard deviation)`` ``[B]`` of the log change since the visit before, 0 at the
        first. Both visits' maps and truths share a scale, which cancels in ``graded.off``."""
        none = graded.weight.new_zeros(len(graded.weight))
        if not self.held:
            return none, none
        both = (graded.weight > 0) & (self.held["weight"] > 0)
        weight = torch.maximum(graded.weight, self.held["weight"]) * both
        weight = weight * self.held["has"][:, None, None, None]
        mean = shared_metric("weighted_multi_map_error", weight.device)
        error = mean([graded.off], [self.held["off"]], weight=weight) / graded.off.shape[1]
        std = none
        if graded.std is not None:
            both_std = (graded.std.square() + self.held["std"].square()).sqrt()
            std = mean([both_std], [torch.zeros_like(both_std)], weight=weight) / both_std.shape[1]
        return error, std

    def planes(self, observation: dict, size: int) -> torch.Tensor:
        """``[B, VISIT_PLANES, size, size]``: zeros at a first visit."""
        like = observation["observed_contrasts"]
        b = len(like)
        if not self.held:
            return like.new_zeros(b, VISIT_PLANES, size, size)
        logs = self.held["logs"].clone()
        at = _MAPS.index("pd")
        logs[:, at : at + 1] -= _log_scale(observation)
        maps = torch.cat([logs, self.held["spread"]], 1) * self.held["has"][:, None, None, None]
        maps = F.adaptive_avg_pool2d(maps.float(), size)
        since = ((self.day - self.held["day"]) / 30.0).log1p() * self.held["has"]
        had = self.day.new_tensor(self.visit) / self.count
        flat = torch.stack([since, had], 1)[:, :, None, None].expand(-1, -1, size, size)
        return torch.cat([maps, flat], 1)

    def ended(self) -> list[bool]:
        """Patients whose visit is over and who have another."""
        return [
            done and visit + 1 < self.count
            for done, visit in zip(self.episode.done, self.visit, strict=True)
        ]

    def score(self, values: dict[str, torch.Tensor], over: torch.Tensor) -> None:
        """Add the ``values`` ``[B]`` of the visits that are ``over`` to the sums of the episode."""
        for name, value in values.items():
            self.sums[name] = self.sums.get(name, 0.0) + value * over

    def turn(self, ended: list[bool], maps: dict, observation: dict, graded: Any,
             history: torch.Tensor) -> None:  # fmt: skip
        """Keep the end of the visit of the patients ``ended`` and bring them back."""
        turned = torch.tensor(ended, device=self.env.device)
        end = self._estimate(maps, observation)
        end |= {"weight": graded.weight, "off": graded.off, "has": turned.to(self.day)}
        if graded.std is not None:
            end["std"] = graded.std
        for name, value in end.items():
            old = self.held.get(name, torch.zeros_like(value))
            self.held[name] = torch.where(turned.view(-1, *[1] * (value.dim() - 1)), value, old)
        if history.numel():
            self.history.keep(turned, self.visit, self.day, history)
        episode = self.episode
        self.score({"seconds": self.day.new_tensor(episode.used)}, turned)
        self.score({"takes": self.day.new_tensor(episode.takes)}, turned[:, None])
        for b, comes_back in enumerate(ended):
            if comes_back:
                begin_next(self.env, episode, b)
        self._days()


def _log_scale(observation: dict) -> torch.Tensor:
    return observation["scale"].log()[:, None, None, None]
