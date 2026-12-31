"""Validation of ``training.multi_parameter.scan_policy``: each policy acquires every session
contrast by contrast at one time budget, and the maps it ends with are scored against the truth."""

from __future__ import annotations

from typing import Any, cast

import torch

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan, generator_from_seed
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.protocol_policy import run_policy, scan_information

from .multi_param_acquisition import log_var_of, map_std, read_acquisition
from .multi_param_terms import (
    MAP_UNITS,
    averages_of,
    lesion_weights,
    log_error,
    map_mask,
    protocols_of,
    require,
)

__all__ = ["score_policies"]

#: ``acquisition_vector`` entry holding the image noise over the item's scale.
_NOISE = 10
#: Lesion voxels count this much more in a policy's score.
_LESION_BOOST = 9.0


def mask_scan_seconds(
    contrast_mask: torch.Tensor, protocols: list, averages: list[int]
) -> torch.Tensor:
    """``[B, N]``: repetition time times the number of sampled phase-encode lines and averages; a
    session's table holds no echo train (:func:`..scan_limits.scan_seconds` reads it)."""
    lines = contrast_mask.amax(-1).sum(-1)
    per_line = [tr * 1e-3 * n for (tr, _, _), n in zip(protocols, averages, strict=True)]
    return lines * lines.new_tensor(per_line)


def score_policies(strategy: Any, observed: torch.Tensor, batch: Any) -> dict[str, torch.Tensor]:
    """``val_policy_<name>_error``, ``_seconds``, ``_scans`` and ``_share<i>`` per policy."""
    cfg = strategy._mp_cfg
    policy = cfg.scan_policy
    names = [n for n in cfg.parameters if n in MAP_UNITS]
    network = strategy.env.generator
    inputs = strategy._contrast_inputs(batch)
    table = read_batch_field(batch, "acquisition_params")
    protocols = protocols_of(table)
    sampled = read_batch_field(batch, "contrast_mask").to(observed.device, observed.dtype)
    noise = read_acquisition(batch, observed.device)[:, :, _NOISE]
    contrasts = observed.shape[1]
    order = policy.order or list(range(contrasts))
    if sorted(order) != list(range(contrasts)):
        raise ValueError(f"scan_policy.order must list 0..{contrasts - 1} once each, got {order}")
    order = torch.tensor(order, device=observed.device)
    localiser = observed[:, order[0]]
    head = (localiser > 0.1 * localiser.amax((-2, -1), keepdim=True)).to(observed.dtype)[:, None]
    fraction = sampled.mean((-2, -1))
    width = sampled.amax(-2).mean(-1)

    def value(maps: dict[str, torch.Tensor]) -> torch.Tensor:
        estimate = torch.cat([require(maps, n) for n in ("t1", "t2", "pd", "adc")], dim=1)
        var = torch.cat(
            [
                map_std(cast(torch.Tensor, log_var_of(maps, n)), cfg.likelihood).square()
                for n in ("t1", "t2", "pd", "adc")
            ],
            dim=1,
        )
        return scan_information(estimate, var, protocols, noise, width, fraction, head)

    truth = {n: require(batch, n) for n in names}
    weights = lesion_weights(batch, map_mask(batch, truth[names[0]]), _LESION_BOOST)
    plan = SeedPlan.from_settings(strategy.config)
    out: dict[str, torch.Tensor] = {}
    for name in policy.policies:
        present, used, maps = run_policy(
            name,
            estimate=lambda present: network(observed, **inputs, present=present),
            value=value,
            cost=mask_scan_seconds(sampled, protocols, averages_of(table)),
            budget=policy.budget_s,
            order=order,
            # One draw per batch, the same at every validation pass.
            generator=generator_from_seed(
                plan.stream_bits(
                    SeedStream.VALIDATION_DRAW, "scan_policy", observed.shape[0], bits=62
                )
            ),
        )
        errors = [log_error(require(maps, n), truth[n], n, weights) for n in names]
        out[f"val_policy_{name}_error"] = torch.stack(errors).mean()
        out[f"val_policy_{name}_seconds"] = used.mean()
        out[f"val_policy_{name}_scans"] = present.sum(1).mean()
        for i, share in enumerate(present.mean(0).unbind()):
            out[f"val_policy_{name}_share{i}"] = share
    return out
