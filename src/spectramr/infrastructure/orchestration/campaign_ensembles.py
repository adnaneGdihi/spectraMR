"""Run the ``campaign.protocol.ensembles`` of a finished campaign (SPEC-LIFECYCLE-001 U6).

Each ensemble is the seeds of one replicate group, scored over the campaign's test manifest, and
leaves ``<campaign_dir>/ensembles/<name>/uncertainty_estimates.npz`` for the uncertainty stage.
Cost: K forward passes per test sample on the evaluator's device; one host copy per sample.
"""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.campaign import CampaignConfigSchema, CampaignExperimentSchema
from spectramr.config.schemas.evaluation_protocol import EnsembleSpec
from spectramr.data.precision import require_device_lift_route
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.orchestration.campaign_seed_pooling import seed_members
from spectramr.infrastructure.reporting.ensemble_reducer import (
    EnsembleReducer,
    UncertaintyBundle,
    write_uncertainty_estimates,
)

Sample = tuple[torch.Tensor, torch.Tensor]
BuildMember = Callable[[str, str], torch.nn.Module]


def ensemble_output_path(campaign_dir: str | Path, name: str) -> Path:
    return Path(campaign_dir) / "ensembles" / name / "uncertainty_estimates.npz"


def run_ensembles(
    specs: Sequence[EnsembleSpec],
    declared: Iterable[CampaignExperimentSchema],
    evaluable: Sequence,
    campaign_dir: str | Path,
    samples: Sequence[Sample],
    build_member: BuildMember,
    device: torch.device,
) -> dict[str, Path]:
    """Write one npz per spec; ``build_member(config_path, checkpoint_path)`` returns a loaded model.

    Raises ``ConfigurationError`` for a group with fewer than 2 finished seeds, or no test samples.
    """
    if not samples:
        raise ConfigurationError(
            "protocol.ensembles need test samples; the test manifest is empty."
        )
    require_device_lift_route("campaign ensemble evaluation")
    seeds = seed_members(declared)
    paths: dict[str, Path] = {}
    for spec in specs:
        arms = sorted(
            (
                e
                for e in evaluable
                if e.name in seeds and seeds[e.name].group == spec.replicate_group
            ),
            key=lambda e: seeds[e.name].seed,
        )
        if len(arms) < 2:
            raise ConfigurationError(
                f"ensemble {spec.name!r}: replicate group {spec.replicate_group!r} has "
                f"{len(arms)} finished seed arm(s); a deep ensemble needs at least 2."
            )
        for arm in arms:
            if not arm.checkpoint_path or not Path(arm.checkpoint_path).exists():
                raise ConfigurationError(f"ensemble {spec.name!r}: {arm.name!r} has no checkpoint.")
        reducer = EnsembleReducer(
            spec,
            lambda i, _a=arms: build_member(_a[i].config_path, _a[i].checkpoint_path).to(device),
            len(arms),
        )
        means, variances, targets = [], [], []
        for inp, tgt in samples:
            x = (inp.unsqueeze(0) if inp.ndim == 3 else inp).to(device)
            mean, var = reducer.update(x)
            means.append(mean.cpu())
            variances.append(var.cpu())
            targets.append((tgt.unsqueeze(0) if tgt.ndim == 3 else tgt).cpu())
        bundle = UncertaintyBundle(torch.cat(means), torch.cat(targets), torch.cat(variances))
        paths[spec.name] = write_uncertainty_estimates(
            ensemble_output_path(campaign_dir, spec.name), bundle
        )
    return paths


def run_protocol_ensembles(
    evaluator: Any, state: Any, campaign: CampaignConfigSchema | None
) -> dict[str, Path]:
    """Score each ``protocol.ensembles`` spec over the test manifest; ``{}`` when none is declared."""
    specs = campaign.protocol.ensembles if campaign and campaign.protocol else []
    if not specs:
        return {}
    if not evaluator.config.compute_uncertainty:
        raise ConfigurationError("protocol.ensembles need evaluation.compute_uncertainty: true.")
    if not getattr(state, "test_manifest", None):
        raise ConfigurationError("protocol.ensembles need a campaign test_manifest; none is set.")
    from spectramr.core.compute_device import resolve_torch_device

    device = torch.device(
        resolve_torch_device("auto", pipeline="evaluate", source="campaign_evaluator").device
    )

    def build(config_path: str, checkpoint_path: str) -> torch.nn.Module:
        return evaluator._reconstruct_model_from_config(
            config_path,
            checkpoint_path,
            device,
            legacy_checkpoint_timesteps=evaluator.legacy_checkpoint_timesteps,
            pe_gap_rule=evaluator.pe_gap_rule,
        )

    return run_ensembles(
        specs,
        campaign.enabled_experiments,
        state.evaluable,
        state.campaign_dir,
        evaluator._load_test_samples(state.test_manifest),
        build,
        device,
    )
