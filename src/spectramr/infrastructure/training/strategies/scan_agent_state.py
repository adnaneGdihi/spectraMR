"""What a scan policy refuses at start, reads of an episode, and how the episode is scored. The
score reads the true maps of the simulation; the state does not."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

from spectramr.core.metrics.registry import shared_metric
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.data.plane.datasets.scanner_twin import patient_of, twin_cells
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.distributed.owned_modules import backend_of
from spectramr.infrastructure.training.mixed_precision import resolve_amp_precision
from spectramr.infrastructure.training.scan_history_extra import history_with_extras
from spectramr.infrastructure.training.scan_redo import redo_columns, redo_width

from .multi_param_acquisition import log_var_of, map_std
from .multi_param_inputs import strategy_inputs
from .multi_param_terms import log_of, require
from .scan_agent_universal import (
    STATE_OUTPUTS,
    refuse_joint,
    refuse_outputs,
    refuse_terms,
    state_planes,
)
from .scan_agent_visits import VISIT_PLANES

__all__ = [
    "MAPS", "Graded", "batch_patients", "grade", "mapped", "planes_of", "rank_writes",
    "refuse_config", "state_width", "where_images_show",
]  # fmt: skip

MAPS = ("t1", "t2", "pd", "adc")


def std_of(maps: dict[str, torch.Tensor], name: str, likelihood: str) -> torch.Tensor:
    """Predicted standard deviation of one map's log error."""
    if (log_var := log_var_of(maps, name)) is None:
        raise ValueError(f"the network predicts no variance of {name!r}")
    return map_std(log_var, likelihood)


def refuse_config(config: Any, cfg: Any, network: Any, data: Any, chains: Any = None) -> None:
    """Refuse what the policy, the mapping network and the simulator cannot do together."""
    agent = cfg.scan_agent
    if declared := sorted(k for k in ("pre_model", "pre_loss_target") if (chains or {}).get(k)):
        raise ValueError(
            f"scan_agent simulates its own inputs: adapter chains {declared} are unread"
        )
    if data is None:
        raise ValueError("scan_agent scans simulated patients: it needs data.scanner_twin")
    if cfg.scan_policy is not None:
        raise ValueError("set scan_agent or scan_policy, not both: each picks the next scan")
    reads_variance = agent.reward.uncertainty_weight > 0 or "greedy" in agent.baselines
    if reads_variance and (
        not getattr(network, "predicts_variance", False) or cfg.likelihood == "none"
    ):
        raise ValueError(
            "scan_agent reads the mapping network's uncertainty (reward.uncertainty_weight, "
            "greedy): set model_kwargs.uncertainty and training.multi_parameter.likelihood"
        )
    fusion = getattr(getattr(network, "mapper", network), "fusion", None)
    if getattr(network, "reads_neighbors", False):
        raise ValueError("scan_agent scans one slice: model_kwargs.neighbor_slices is not offered")
    if getattr(agent, "actions", "menu") == "settings":
        _refuse_settings(network, fusion)
    elif fusion is None and len(agent.menu) != config.model.in_channels:
        raise ValueError(
            f"the mapping network stacks {config.model.in_channels} contrasts; "
            f"scan_agent.menu has {len(agent.menu)} rows"
        )
    if agent.joint and (cfg.contrast_weight or cfg.uncertainty_weighting):
        raise ValueError(
            "scan_agent.joint trains on acquired scans alone: contrast_weight must be 0 and "
            "uncertainty_weighting false"
        )
    real = agent.episodes and agent.episodes.real
    if real and real.preset not in (None, *(offered := agent.scanners or list(data.scanners))):
        raise ValueError(f"scan_agent.episodes.real.preset {real.preset!r} is not one of {offered}")
    if "greedy" in agent.baselines and any(
        row.scan.family != "spin_echo" or row.scan.file for row in agent.menu.values()
    ):
        raise ValueError("scan_agent.baselines: greedy knows the signal of spin echoes only")
    refuse_outputs(agent.state_outputs, network)
    refuse_terms(agent, STATE_OUTPUTS["faults"].has(network))
    refuse_joint(cfg, agent)
    _refuse_unscaled_half_precision(config)


def rank_writes(config: Any) -> bool:
    """Rank 0, and any rank that scores patients of its own share."""
    return RankUtility.is_main_rank() or config.validation.loader.shard_across_ranks


def _refuse_unscaled_half_precision(config: Any) -> None:
    """The engine scales its own loss only; the policy steps beside it, without a scaler."""
    if backend_of(getattr(config, "parallel", None)) != "deepspeed":
        return
    precision = config.optimization.precision
    if resolve_amp_precision(precision.enabled, precision.dtype) == (True, "fp16"):
        raise ValueError(
            "scan_agent under parallel.strategy: deepspeed would train its policy in fp16 without "
            "loss scaling: set optimization.precision.enabled: false or dtype: bfloat16"
        )


def batch_patients(menu: Any, agent: Any, batch: Any) -> tuple[list[Any], list[str | None]]:
    """The patient of each item of a simulated batch, and the scanner it is scanned on."""
    subjects = read_batch_field(batch, "subject_id")
    cells = read_batch_field(batch, "condition_index")
    if subjects is None or cells is None:
        raise ValueError("scan_agent needs the batch's subject_id and condition_index")
    table = twin_cells(menu.config, menu.scanner)
    own = [table[i].preset for i in cells.tolist()]
    if agent.scanners is not None:
        own = [agent.scanners[0]] * len(own)
    return [patient_of(s) for s in subjects], own


def _refuse_settings(network: Any, fusion: Any) -> None:
    """Free settings give scans the network cannot tell by their channel or one batch protocol."""
    if fusion is None or not getattr(network, "reads_acquisition", False):
        raise ValueError(
            "scan_agent.actions: settings needs model_kwargs.contrast_fusion: set and "
            "acquisition_conditioning: a stacked network reads a contrast by its channel"
        )
    if getattr(network, "reads_protocols", False):
        raise ValueError(
            "scan_agent.actions: settings cannot use model_kwargs.adc_from_diffusion: it reads "
            "one protocol table for the whole batch"
        )


def mapped(
    objective: Any, observation: dict[str, Any], request: tuple | None = None
) -> dict[str, torch.Tensor]:
    """``request``: the contrasts to synthesise, when a term reads them."""
    network = unwrap_model(objective.mapper)
    if getattr(network, "synthesis", None) is None:
        inputs = objective.strategy._contrast_inputs(observation)
    else:
        if request is None:  # its synthesised contrast is read by nothing here: any will do
            like = observation["observed_contrasts"]
            params = like.new_tensor([1000.0, 10.0, 0.0, 0.0]).expand(like.shape[0], 1, 4)
            request = (("spin_echo",), params)
        inputs = strategy_inputs(objective.strategy, observation, request)
    inputs["present"] = observation["present"]
    return objective.mapper(observation["observed_contrasts"], **inputs)


class Graded(NamedTuple):
    """``error`` and ``unsure`` ``[B]``. For an arm with several visits also, over the ``K`` scored
    maps, what they were read from."""

    error: torch.Tensor
    unsure: torch.Tensor
    weight: torch.Tensor | None = None  #: [B, 1, H, W]
    off: torch.Tensor | None = None  #: [B, K, H, W] log estimate minus log truth
    std: torch.Tensor | None = None  #: [B, K, H, W]; None where the reward reads none


def where_images_show(observation: dict) -> torch.Tensor:
    """``[B, 1, H, W]``: the object as the acquired images show it."""
    seen = observation["observed_contrasts"].amax(1, keepdim=True)
    return (seen > 0.1 * seen.amax((-2, -1), keepdim=True)).to(seen.dtype)


def grade(
    objective: Any, maps: dict, episode: Any, observation: dict, shown: torch.Tensor | None = None
) -> Graded:
    """Per patient, the lesion-weighted log map error, the mean standard deviation and what they came
    from. ``shown`` ``[B, 1, H, W]``: the object of a reward without truth."""
    if objective.env.recorded:  # a measured person has no truth
        none = observation["scale"].new_full(observation["scale"].shape, float("nan"))
        return Graded(none, none)
    truth = objective.env.truth(episode, observation["scale"])
    weight = truth["map_mask"] * (1.0 + objective.agent.reward.lesion_boost * truth["lesion_mask"])
    names = [n for n in objective.cfg.parameters if n in MAPS]
    found = [log_of(require(maps, n), n) for n in names]
    true = [log_of(require(truth, n), n) for n in names]
    error = shared_metric("weighted_multi_map_error", weight.device)(found, true, weight=weight)
    if objective.agent.reward.truth_free:  # ``error`` is then reported, never rewarded
        assert shown is not None  # EpisodeTerms.look
        weight = shown
    total = weight.sum((1, 2, 3)).clamp_min(1.0)
    unsure, stds = torch.zeros_like(error), []
    if objective.agent.reward.uncertainty_weight:
        for n in names:
            std = std_of(maps, n, objective.cfg.likelihood)
            unsure = unsure + (std * weight).sum((1, 2, 3)) / (len(names) * total)
            stds.append(std)
    if objective.agent.visits is None:
        return Graded(error, unsure)
    off = torch.cat(found, 1) - torch.cat(true, 1)
    return Graded(error, unsure, weight, off, torch.cat(stds, 1) if stds else None)


def state_width(env: Any, agent: Any) -> int:
    """Channels of the planes of :func:`planes_of`."""
    width = 2 * len(MAPS) + sum(STATE_OUTPUTS[n].channels for n in agent.state_outputs)
    width += len(env.choices) + (len(env.menu.presets) if env.menu.choose else 0) + redo_width(env)
    return width + (0 if agent.visits is None else VISIT_PLANES)


def planes_of(
    objective: Any, maps: dict, episode: Any, observation: dict, carried: Any = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The policy's state: log maps, their log variances, how often each row was scanned, the chosen
    scanner and, with ``redo``, what it would repeat; the share of the time budget used; and with
    ``state: settings`` the scans had (else empty). ``carried``: what earlier visits left."""
    like = observation["observed_contrasts"]
    b, _, h, w = like.shape
    seen = observation["present"].amax(1)[:, None, None, None]
    logs = [log_of(require(maps, n), n) * seen for n in MAPS]
    found = [log_var_of(maps, n) for n in MAPS]
    logs += [torch.zeros_like(logs[0]) if v is None else v * seen for v in found]
    logs += state_planes(objective.agent.state_outputs, maps, seen, (h, w))
    menu = objective.env.menu
    counts = objective.env.counts(episode)
    if menu.choose:
        for row, preset, chosen in zip(counts, episode.presets, episode.chosen, strict=True):
            row += [float(chosen and preset == p) for p in menu.presets]
    if objective.env.redo:
        for row, more in zip(counts, redo_columns(objective.env, episode), strict=True):
            row += more
    flat = like.new_tensor(counts)[:, :, None, None].expand(-1, -1, h, w)
    size = objective.agent.network.image_size
    planes = F.adaptive_avg_pool2d(torch.cat([*logs, flat], dim=1).float(), size)
    if carried is not None:
        planes = torch.cat([planes, carried.planes(observation, size)], dim=1)
    used = like.new_tensor(episode.used) / menu.limits.budget_s
    if objective.agent.state == "settings":
        history = history_with_extras(objective.env, objective.agent, episode, observation)
        if carried is not None:
            history = carried.history.joined(history, carried.day)
    else:
        history = like.new_zeros(b, 0)
    return planes, used[:, None, None, None].expand(b, 1, size, size), history
