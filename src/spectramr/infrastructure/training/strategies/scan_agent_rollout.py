"""What one batch of scan episodes leaves behind, and how a step of it is rewarded."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import torch

from spectramr.infrastructure.distributed.distributed_training import RankUtility

__all__ = [
    "REWARD_SCALES", "Rollout", "baseline_action", "play_blind", "require_finished",
    "write_provenance",
]  # fmt: skip

#: ``reward.scale`` to the reward of a step that spent ``minutes`` of scan time.
REWARD_SCALES: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "total": lambda fall, minutes: fall,
    "per_minute": lambda fall, minutes: fall / torch.where(minutes > 0, minutes, 1.0),
}


class Rollout(NamedTuple):
    """``[T, B, ...]`` of one batch of episodes, and where they ended."""

    planes: torch.Tensor
    used: torch.Tensor
    history: torch.Tensor  #: [T, B, ...] the scans had; empty with ``state: counts``
    valid: torch.Tensor
    actions: torch.Tensor
    draws: torch.Tensor  #: [T, B, D] of the continuous settings; D = 0 on a menu
    log_p: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    alive: torch.Tensor
    episode: Any
    observation: dict[str, Any]
    first_maps: dict[str, torch.Tensor]  #: after the localiser
    maps: dict[str, torch.Tensor]  #: at the end
    error: torch.Tensor  #: [B] lesion-weighted log map error at the end
    uncertainty: torch.Tensor  #: [B]
    found: dict[str, torch.Tensor]  #: [B, ...] seconds, takes and the scores of further terms


def baseline_action(choose: Callable, turn: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(action [B], settings [B, D] or None)`` of a baseline's turn."""
    action = choose(turn)
    if not turn.env.params:
        return action, None
    # Drawn for every baseline; a menu row ignores them.
    fractions = torch.rand((len(action), turn.env.params), generator=turn.generator)
    fractions = fractions.to(action.device)
    for b, settings in turn.chosen.items():
        fractions[b] = fractions.new_tensor(settings)
    return action, fractions


def require_finished(episode: Any) -> None:
    if open_ := [b for b, done in enumerate(episode.done) if not done]:
        raise RuntimeError(
            f"scan_agent: patients {open_} are still being scanned after the longest episode the "
            "environment allows for: their score would be that of an unfinished visit"
        )


def play_blind(
    env: Any, episode: Any, choose: Callable, turn_of: Callable[[], Any], look: Callable[[], None]
) -> None:
    """An episode of a baseline that reads no maps: nothing is reconstructed between its scans.
    ``look`` is called after the reset and after each step."""
    look()
    for _ in range(env.longest_episode):
        if all(episode.done):
            return
        action, fractions = baseline_action(choose, turn_of())
        draws = None if fractions is None else fractions.tolist()
        env.step(episode, action.tolist(), draws)
        look()
    require_finished(episode)


def write_provenance(output_dir: str, record: dict[str, Any]) -> None:
    """``<output_dir>/scan_agent/provenance.json``: what the policy was given, from rank 0."""
    if not RankUtility.is_main_rank():
        return
    out = Path(output_dir) / "scan_agent"
    out.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(json.dumps(record, indent=2, sort_keys=True))
