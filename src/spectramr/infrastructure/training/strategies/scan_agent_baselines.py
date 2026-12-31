"""What a learned scan policy is compared with, at the same time budget. Each baseline scans until
nothing fits; on several scanners ``random`` draws one and the others take the first."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import torch

from spectramr.infrastructure.training.protocol_policy import PROTOCOL_POLICIES, scan_information
from spectramr.infrastructure.training.scan_design import Plan

from .multi_param_terms import require
from .scan_agent_state import std_of

__all__ = ["MAP_READERS", "SCAN_BASELINES", "Turn", "register_scan_baseline"]

_MAPS = ("t1", "t2", "pd", "adc")


class Turn(NamedTuple):
    """One decision of ``B`` patients."""

    env: Any
    episode: Any
    observation: dict[str, Any]
    maps: dict[str, torch.Tensor]
    valid: torch.Tensor  #: [B, actions]
    generator: torch.Generator
    likelihood: str
    single: int = -1  #: the row ``best_single`` repeats
    plans: Mapping[str, Plan] | None = None  #: per scanner preset, for the plan baselines
    chosen: dict[int, tuple[float, ...]] | None = (
        None  #: out: patient to the settings of its action
    )


#: ``(turn) -> action [B]``.
SCAN_BASELINES: dict[str, Callable[[Turn], torch.Tensor]] = {}


#: Baselines that read ``Turn.maps`` and ``observation``; the others are given neither.
MAP_READERS: set[Callable] = set()


def register_scan_baseline(name: str, *, reads_maps: bool = False) -> Callable:
    def add(choose: Callable) -> Callable:
        if SCAN_BASELINES.setdefault(name, choose) is not choose:
            raise ValueError(f"scan baseline {name!r} is registered twice")
        if reads_maps:
            MAP_READERS.add(choose)
        return choose

    return add


def _rows(turn: Turn) -> torch.Tensor:
    return turn.env.cycle_rows(turn.episode, turn.valid)[0]


def _else_stop(turn: Turn, rows: torch.Tensor, choice: torch.Tensor) -> torch.Tensor:
    """``choice`` where a row fits; else the first scanner while one is to be chosen, else stop."""
    other = turn.valid[:, turn.env.stop + 1 : turn.env.scanner_end]
    fallback = torch.full_like(choice, turn.env.stop)
    if other.shape[1]:
        fallback = torch.where(other.any(1), turn.env.stop + 1 + other.float().argmax(1), fallback)
    return torch.where(rows.any(1), choice, fallback)


@register_scan_baseline("random")
def random_scan(turn: Turn) -> torch.Tensor:
    stop = turn.env.stop
    # Neither a repeat of the last scan nor a menu row of free settings is drawn.
    valid = turn.valid[:, : turn.env.scanner_end]
    allowed = valid.clone()
    allowed[:, stop] = ~valid[:, torch.arange(valid.shape[1]) != stop].any(1)
    zeros = allowed.new_zeros(allowed.shape, dtype=torch.float32)
    return PROTOCOL_POLICIES["random"](zeros, allowed, generator=turn.generator)


@register_scan_baseline("fixed")
def fixed_cycle(turn: Turn) -> torch.Tensor:
    """The menu in order, again from the start while time remains."""
    rows, takes, first = turn.env.cycle_rows(turn.episode, turn.valid)
    fewest = takes.masked_fill(~rows, takes.max() + 1).amin(1, keepdim=True)
    order = torch.arange(rows.shape[1], device=rows.device)
    row = PROTOCOL_POLICIES["fixed"](rows.float(), rows & (takes == fewest), order=order)
    return _else_stop(turn, rows, first + row)


@register_scan_baseline("best_single")
def single_row(turn: Turn) -> torch.Tensor:
    rows = _rows(turn)
    only = torch.zeros_like(rows)
    only[:, turn.single] = rows[:, turn.single]
    return _else_stop(turn, only, torch.full((rows.shape[0],), turn.single, device=rows.device))


@register_scan_baseline("greedy", reads_maps=True)
def greedy_gain(turn: Turn) -> torch.Tensor:
    """The most information per second, from the network's variances (spin-echo rows)."""
    env, episode, rows = turn.env, turn.episode, _rows(turn)
    menu, obs = env.menu, turn.observation
    estimate = torch.cat([require(turn.maps, n) for n in _MAPS], dim=1)
    var = torch.cat([std_of(turn.maps, n, turn.likelihood).square() for n in _MAPS], dim=1)
    protocols = [(menu.row(i).timing.tr_ms, menu.row(i).timing.te_ms, menu.row(i).b_value)
                 for i in range(len(menu.names))]  # fmt: skip
    first = obs["observed_contrasts"][:, menu.localiser]
    head = (first > 0.1 * first.amax((-2, -1), keepdim=True)).to(first.dtype)[:, None]
    width = [menu.row(i).matrix / menu.config.matrix for i in range(len(menu.names))]
    # A sample's noise is proportional to the matrix of its scan, so the localiser's gives every
    # row's; averages lower it.
    noise = episode.noise[:, menu.localiser] / obs["scale"] / width[menu.localiser]
    scale = [menu.rows[n].nex ** -0.5 * w for n, w in zip(menu.names, width, strict=True)]
    fraction = [
        [len(menu.lines[p, i]) * menu.row(i).matrix / menu.config.matrix**2
         for i in range(len(menu.names))]
        for p in episode.presets
    ]  # fmt: skip
    seconds = [[menu.seconds[p, i] for i in range(len(menu.names))] for p in episode.presets]
    gain = scan_information(
        estimate,
        var,
        protocols,
        noise[:, None] * noise.new_tensor(scale),
        noise.new_tensor(width),
        noise.new_tensor(fraction),
        head,
    )
    score = gain / noise.new_tensor(seconds)
    return _else_stop(turn, rows, PROTOCOL_POLICIES["greedy"](score, rows))


@register_scan_baseline("fisher_design")
@register_scan_baseline("best_plan")
def planned_scans(turn: Turn) -> torch.Tensor:
    """The next scan of the plan of the patient's scanner; stop at its end."""
    env, episode = turn.env, turn.episode
    local = env.menu.localiser
    counted = int(env.menu.rows[env.menu.names[local]].scan.family in env.families)
    assert turn.plans is not None and turn.chosen is not None  # the rollout's plan turns
    out = []
    for b, preset in enumerate(episode.presets):
        if not episode.chosen[b]:
            out.append(env.stop + 1)
            continue
        at = sum(episode.takes[b]) - counted * episode.row_takes[b][local]
        plan = turn.plans[preset]
        if episode.done[b] or at >= len(plan) or not turn.valid[b, plan[at][0]]:
            out.append(env.stop)
            continue
        out.append(plan[at][0])
        turn.chosen[b] = plan[at][1]
    return torch.tensor(out, device=turn.valid.device)
