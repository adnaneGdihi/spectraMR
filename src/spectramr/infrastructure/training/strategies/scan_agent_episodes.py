"""What a trained scan policy did, person by person (``scan_agent.episodes``): the order of scans,
the time, and the maps with their uncertainty after each, for the policy, ``random`` and ``fixed``
at one budget. Simulated people are scored against the truth; measured ones only by how well a
contrast not yet taken is predicted. A research record, not a clinical recommendation."""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.data.builders.real_sessions import recorded_people
from spectramr.data.plane.writers.service import WRITER
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.physics.signal_models.contrast_formulas import contrast_signal
from spectramr.infrastructure.training.scan_recorded import RecordedEnvironment

from .multi_param_acquisition import log_var_of, map_std
from .scan_agent_baselines import SCAN_BASELINES
from .scan_agent_state import MAPS, mapped, rank_writes

__all__ = ["EpisodeTrace", "infer_blocker", "report_recorded", "report_simulated"]

logger = logging.getLogger(__name__)

POLICIES = ("policy", "random", "fixed")
Draws = Callable[[Any], torch.Generator]


def infer_blocker(config: Any) -> str | None:
    """Why plain ``infer`` cannot serve a scan-agent arm: it would run the mapping network alone."""
    training = getattr(config, "training", None)
    block = getattr(training, "multi_parameter", None)
    if getattr(block, "scan_agent", None) is None:
        return None
    return (
        "a scan_agent policy is played by the strategy; plain infer would run the mapping network "
        "and ignore it. Use `infer --test-split` or `train --validate-only` with scan_agent.episodes"
    )


class EpisodeTrace:
    """``rollout``'s ``on_scan``: one record after the localiser and after each step."""

    def __init__(self, objective: Any, left_out: Any = None) -> None:
        self.objective, self.left_out = objective, left_out
        self.steps: list[list[dict]] = []
        self.arrays: list[dict[str, list[np.ndarray]]] = []
        self._seconds: list[list[float]] = []

    def __call__(
        self, episode: Any, maps: dict, error: torch.Tensor, came_back: list[bool] | None = None
    ) -> None:
        """``came_back``: the patients at the start of a new visit; the others did nothing."""
        env = self.objective.env
        had, errors = env.scans_of(episode), error.tolist()
        found = _maps_of(maps, self.objective.cfg.likelihood)
        if not self.steps:
            self.steps = [[] for _ in had]
            self.arrays = [{} for _ in had]
            self._seconds = [[0.0] * len(row) for row in had]
        for b, row in enumerate(had):
            if came_back is not None:
                if not came_back[b]:
                    continue
                self._seconds[b] = []
            before = self._seconds[b] + [0.0] * (len(row) - len(self._seconds[b]))
            record: dict[str, Any] = {
                "scans": [
                    _named(env, episode, b, i)
                    for i, ((_, now), was) in enumerate(zip(row, before, strict=True))
                    if now > was
                ],
                "seconds": episode.used[b],
                "scanner": episode.presets[b] if episode.chosen[b] else None,
                "stopped": bool(episode.done[b]),
            }
            self._seconds[b] = [s for _, s in row]
            if (visits := env.visits) is not None:
                patient = episode.patients[b]
                record |= {"visit": patient[3], "day": visits.day(patient)}
            if env.redo:
                record["redone"] = episode.redone[b]
            if not env.recorded:
                record["error"] = errors[b]
            if self.left_out is not None:
                record["left_out_nmse"] = self.left_out(episode, maps)
            self.steps[b].append(record)
            for name, value in found.items():
                self.arrays[b].setdefault(name, []).append(value[b])


def _named(env: Any, episode: Any, b: int, slot: int) -> Any:
    """A menu row's name, or the settings of the slot's scan."""
    if env.params:
        protocol = episode.slots[b][slot][1]
        return env.menu.config.protocols[protocol].model_dump(mode="json", exclude_unset=True)
    return env.menu.names[slot]


def _maps_of(maps: dict, likelihood: str) -> dict[str, np.ndarray]:
    """Host copies of the maps of every patient, and of their log standard deviations."""
    out = {}
    for name in MAPS:
        key = name if name in maps else f"{name}_ms"
        if key not in maps:
            continue
        out[name] = maps[key].float().cpu().numpy()
        if (log_var := log_var_of(maps, name)) is not None:
            out[f"{name}_log_std"] = map_std(log_var, likelihood).float().cpu().numpy()
    return out


def _play(
    objective: Any, patients: list, presets: list, draws: Draws, left_out: Any = None,
    policy: EpisodeTrace | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The trace of each policy; ``policy``: that of an episode already played."""
    traces = {}
    for name in POLICIES:
        if name == "policy" and policy is not None:
            traces[name] = policy
            continue
        trace = traces[name] = EpisodeTrace(objective, left_out)
        chooser = SCAN_BASELINES.get(name)
        objective.rollout(patients, presets, draws(objective), chooser, on_scan=trace)
    return traces


def _write(out: Path, who: str, record: dict, traces: dict[str, Any], b: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    record = {**record, "policies": {n: t.steps[b] for n, t in traces.items()}}
    (out / f"{who}.json").write_text(json.dumps(record, indent=1))
    arrays = {
        f"{n}/{key}": np.stack(values)
        for n, t in traces.items()
        for key, values in t.arrays[b].items()
    }
    WRITER.write_arrays(out / f"{who}.npz", arrays)


def _folder(objective: Any) -> Path:
    return Path(objective.strategy.config.training.output_dir) / "scan_agent" / "episodes"


def report_simulated(
    objective: Any, patients: list, presets: list, draws: Draws, policy: EpisodeTrace | None = None
) -> None:
    """``draws``: the generator of the scoring pass, so ``random`` is the scored one. ``policy``:
    the trace of the scored episodes, which are then not played again."""
    writes = rank_writes(objective.strategy.config)
    if not writes and not objective.collective:
        return
    traces = _play(objective, patients, presets, draws, policy=policy)
    if not writes:
        return
    for b, (split, name, index) in enumerate(patients):
        who = f"{split}_{name.replace('/', '-')}_{index:04d}"
        if not objective.env.menu.choose:  # else the policy picks the scanner
            who += f"_{presets[b] or objective.env.menu.default_preset}"
        record = {"simulated": True, "person": who, "budget_s": objective.env.menu.limits.budget_s}
        _write(_folder(objective), who, record, traces, b)


def _left_out(objective: Any, env: RecordedEnvironment, item: dict, contrasts: list) -> Any:
    """``(episode, maps) -> {contrast: NMSE}`` of each contrast not yet taken, predicted from the
    maps (or the synthesis output) and compared, after one fitted gain, with the average of its
    other repetitions, which is noisy itself. None without that reference."""
    network = unwrap_model(objective.mapper)
    reference = item["reference_contrasts"].to(env.device) * item["scale"].to(env.device)
    held = bool(item["has_reference_contrasts"])

    def score(episode: Any, maps: dict) -> dict[str, float] | None:
        if not held:
            return None
        taken = {env.of[i] for i, n in enumerate(episode.takes[0]) if n}
        out = {}
        observation = env.observe(episode)
        for c, row in enumerate(contrasts):
            if c in taken:
                continue
            params = reference.new_tensor(
                [[[env.table[c][k] for k in ("TR_ms", "TE_ms", "TI_ms")] + [0.0]]]
            )
            request = ((row.family,), params)
            if getattr(network, "synthesis", None) is None:
                predicted = contrast_signal(maps, request[0], params)[0, 0]
            else:
                predicted = mapped(objective, observation, request)["synthesis"][0, 0]
            truth = reference[c] / observation["scale"][0]
            gain = (predicted * truth).sum().clamp_min(0) / predicted.square().sum().clamp_min(
                1e-18
            )
            out[row.contrast] = float(
                (gain * predicted - truth).square().sum() / truth.square().sum().clamp_min(1e-18)
            )
        return out

    return score


def report_recorded(objective: Any, draws: Draws) -> None:
    """Episodes over the measured contrasts of ``scan_agent.episodes.real``'s people. Rank 0 plays and
    writes them; the others play along only where the forward needs every rank."""
    if not (RankUtility.is_main_rank() or objective.collective):
        return
    block = objective.agent.episodes.real
    if getattr(unwrap_model(objective.mapper), "reads_protocols", False):
        raise ValueError(
            "scan_agent.episodes.real cannot use model_kwargs.adc_from_diffusion: it keeps the "
            "first batch's protocols"
        )
    dataset = recorded_people(block.reader, block.session_files)
    people = sorted({row["subject_id"] for row in dataset.split_records()})
    objective.weights.refuse_people(people, use="played on")
    contrasts = block.reader.contrasts
    names = [c.contrast for c in contrasts]
    menu = objective.env.menu
    preset = block.preset or menu.default_preset
    count = len(dataset) if block.max_items is None else min(len(dataset), block.max_items)
    for index in range(count):
        item = dataset[index]
        env = RecordedEnvironment(objective.env, item, names, block.rows, preset)
        player = copy.copy(objective)
        player.env = env
        who = item["file_id"]
        patients = [("real", item["subject_id"], int(item["slice_index"]))]
        score = _left_out(player, env, item, contrasts)
        traces = _play(player, patients, [preset], draws, score)
        record = {
            "simulated": False,
            "person": who,
            "research_use_only": True,
            "mapper_training_people_known": objective.weights.people is not None,
            "budget_s": menu.limits.budget_s,
            "seconds_are": "the simulated scanner's times of the menu rows",
            "rows": block.rows,
        }
        if RankUtility.is_main_rank():
            _write(_folder(objective), who, record, traces, 0)
    logger.info("[scan_agent] %d recorded episodes under %s", count, _folder(objective))
