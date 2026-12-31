"""A scan policy on the universal mapping network: the further outputs its state may read, and
what a jointly trained network is fed for each of the network's further terms. SIMULATED data."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from spectramr.data.plane.datasets._scanner_twin_truth import error_truth
from spectramr.infrastructure.physics.signal_models.contrast_formulas import CONTRAST_FORMULAS
from spectramr.infrastructure.training.scan_fault_notes import error_faults
from spectramr.models.multi_param.universal_heads import ERROR_OUTPUTS

__all__ = ["STATE_OUTPUTS", "joint_batch", "refuse_joint", "refuse_outputs", "refuse_terms", "state_planes"]


class StateOutput(NamedTuple):
    """``has``: whether a network returns it; ``planes``: ``[B, channels, H or 1, W or 1]``."""

    channels: int
    has: Callable[[Any], bool]
    planes: Callable[[dict], torch.Tensor]


def _lesion_head(network: Any) -> bool:
    mapper = getattr(network, "mapper", network)
    return getattr(getattr(mapper, "head", None), "num_seg_classes", 0) == 1


def _error(name: str) -> StateOutput:
    spec = ERROR_OUTPUTS[name]

    def planes(maps: dict) -> torch.Tensor:
        value = (maps[name] - spec.offset) / spec.scale
        return value if spec.spatial else value[:, :, None, None]

    def has(network: Any) -> bool:
        return name in getattr(getattr(network, "errors", None), "names", ())

    return StateOutput(spec.channels, has, planes)


#: ``scan_agent.state_outputs`` by name.
STATE_OUTPUTS: dict[str, StateOutput] = {
    "lesion": StateOutput(1, _lesion_head, lambda maps: maps["segmentation"].sigmoid()),
    "anomaly": StateOutput(
        1,
        lambda network: getattr(network, "healthy", None) is not None,
        lambda maps: maps["anomaly"].log1p(),
    ),
    **{name: _error(name) for name in ERROR_OUTPUTS},
}


def refuse_outputs(names: list[str], network: Any) -> None:
    if absent := [n for n in names if not STATE_OUTPUTS[n].has(network)]:
        raise ValueError(
            f"scan_agent.state_outputs {absent}: the mapping network has no such output"
        )


def refuse_terms(agent: Any, network_has_faults: bool) -> None:
    """What a term of the reward cannot be computed from."""
    if agent.faults is not None and agent.faults.estimate and not network_has_faults:
        raise ValueError(
            "scan_agent.faults.estimate: the mapping network has no faults output; list faults "
            "under model_kwargs.error_outputs"
        )
    if not agent.reward.kspace_weight:
        return
    rows = {f"menu row {n!r}": row.scan for n, row in agent.menu.items()}
    without = [
        what for what, scan in rows.items()
        if scan.family not in CONTRAST_FORMULAS or scan.file or scan.asl is not None
        or scan.contrast_minutes is not None
    ]  # fmt: skip
    families = agent.settings.families if agent.settings else {}
    without += [f"family {f!r}" for f in families if f not in CONTRAST_FORMULAS]
    if without:
        raise ValueError(
            f"scan_agent.reward.kspace_weight: no signal formula for {', '.join(without)}; formulas "
            f"exist for {sorted(CONTRAST_FORMULAS)}, without contrast agent or spin labelling"
        )


def state_planes(
    names: list[str], maps: dict, seen: torch.Tensor, size: tuple[int, int]
) -> list[torch.Tensor]:
    return [(STATE_OUTPUTS[n].planes(maps) * seen).expand(-1, -1, *size) for n in names]


def refuse_joint(cfg: Any, agent: Any) -> None:
    """A term a jointly trained network cannot be fed during an episode."""
    block = getattr(cfg, "universal", None)
    if not agent.joint or block is None:
        return
    if block.replay is not None:
        if agent.actions == "settings":
            raise ValueError(
                "scan_agent.joint with actions: settings cannot feed universal.replay: a slot's "
                "sequence family differs between patients, and replay takes one signal formula a "
                "contrast of the batch"
            )
        if block.replay.verify == "simulator":
            raise ValueError("scan_agent does not run universal.replay.verify: simulator")
    rows = list(agent.menu.values())
    for name in ("synthesis", "replay"):
        if (term := getattr(block, name)) is None:
            continue
        for i in range(len(rows)) if term.contrasts is None else term.contrasts:
            if i >= len(rows):
                raise ValueError(
                    f"scan_agent.joint: universal.{name}.contrasts indexes the menu rows, "
                    f"and there is no row {i}"
                )
            scan = rows[i].scan
            if scan.family not in CONTRAST_FORMULAS or scan.contrast_minutes is not None:
                raise ValueError(
                    f"scan_agent.joint: universal.{name} needs a signal formula for menu row "
                    f"{list(agent.menu)[i]!r}; list the others out with its contrasts"
                )


def _references(env: Any, episode: Any, rows: list[int]) -> torch.Tensor:
    """``[B, R, H, W]``: the noise-free image of each menu row on each patient."""
    out = []
    for patient, preset in zip(episode.patients, episode.presets, strict=True):
        scans = [env._scan(patient, preset, i, 0) for i in rows]
        out.append(torch.cat([s.combine(s.reference) for s in scans]))
    return torch.stack(out)


def _request(env: Any, rows: list[int], batch: int) -> tuple[tuple[str, ...], torch.Tensor]:
    names = env.menu.names
    found = [env.menu.row(i) for i in rows]
    params = [[r.timing.tr_ms, r.timing.te_ms, r.timing.ti_ms, r.b_value] for r in found]
    kinds = tuple(env.menu.rows[names[i]].scan.family for i in rows)
    return kinds, torch.tensor(params, device=env.device).expand(batch, -1, -1)


def joint_batch(objective: Any, roll: Any) -> tuple[dict, dict, tuple | None]:
    """``(observation, targets, synthesis request)`` of one mapper update. Without ``universal``
    the targets are the true maps alone."""
    env, block = objective.env, getattr(objective.cfg, "universal", None)
    episode, observation = roll.episode, roll.observation
    scale = observation["scale"]
    truth = env.truth(episode, scale)
    if block is None:
        return observation, truth, None
    batch = {**observation, **truth}
    request = None
    if block.errors is not None:
        found = []
        for patient, preset in zip(episode.patients, episode.presets, strict=True):
            maps, condition = env._scene(patient, preset)
            found.append(error_truth(condition, maps))
        batch.update({k: torch.stack([f[k] for f in found]) for k in found[0]})
        if env.fault_notes is not None:
            batch["error_faults"] = error_faults(episode.notes)
    if block.sharpening is not None:
        batch["reference_contrasts"] = env.references(episode) / scale[:, None, None, None]
    if (term := block.synthesis) is not None:
        rows = list(range(len(env.menu.names))) if term.contrasts is None else term.contrasts
        request = _request(env, rows, len(scale))
        batch["synthesis_reference"] = _references(env, episode, rows) / scale[:, None, None, None]
    if block.replay is not None:
        batch["replay_held"] = observation["present"]
    return observation, batch, request
