"""Scoring-side residual helpers (noise covariance, references) of DiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.core.metrics.heldout_sampler_sums import check_noise_factor
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.strategies.diffusion.config_reads import (
    noise_sigma_source,
    resolved_once,
)
from spectramr.infrastructure.training.strategies.diffusion.metric_merge import (
    member_to_metric_kspace,
)
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import (
    ResidualRung,
    noise_factor,
)
from spectramr.infrastructure.training.utils.coil_scoring_basis import to_raw_basis


def _scoring_noise_covariance(
    self, batch_data: Any, measurement: torch.Tensor, denom_scale: torch.Tensor
) -> torch.Tensor | None:
    """``[B, C, C]`` noise covariance in the scoring frame, for metrics reading ``noise_cov``.

    ``F F^H`` of the DC level's noise factor (``_measurement_noise_sigma`` through
    ``noise_factor``) carried to raw coils and ``denom_scale`` by ``_scoring_noise_factor``,
    the frame ``_measurement_aware_metrics`` scores in. None when no configured metric
    reads it; raises when one does and ``noise_sigma_source`` supplies no level.
    """
    from spectramr.core.metrics.registry import MetricsRegistry
    from spectramr.infrastructure.physics import coil_basis

    computer = self.validation_metrics_computer
    names = computer.get_metric_names() if computer is not None else []
    if not any("noise_cov" in MetricsRegistry.needs(n) for n in names):
        return None
    sigma = self._measurement_noise_sigma(batch_data, measurement)
    source = resolved_once(self, "noise_sigma_source", noise_sigma_source)
    if sigma is None:
        raise ValueError(
            f"a configured metric needs noise_cov, and noise_sigma_source={source!r} "
            "supplies no noise level."
        )
    coils = coil_basis.declared_coil_count(
        measurement, unwrap_model(self.generator_model).out_channels
    )
    factor = self._scoring_noise_factor(noise_factor(source, sigma, coils), denom_scale)
    return factor @ factor.mH


def _scoring_noise_factor(self, factor: torch.Tensor, denom_scale: torch.Tensor) -> torch.Tensor:
    """A ``[B, C, C]`` model-basis noise factor in the scoring frame: raw coils, ``denom_scale``."""
    factor = to_raw_basis(factor.to(denom_scale.device)[..., None], self._scoring_unwhitener)
    return factor[..., 0] * denom_scale.reshape(-1, 1, 1).to(factor.real.dtype)


def _residual_references(
    self,
    rung: ResidualRung,
    mu: torch.Tensor,
    denom_scale: torch.Tensor,
    decompress: bool,
    heldout: dict[str, torch.Tensor],
    mask: torch.Tensor | None,
    *,
    check: bool,
) -> dict[str, Any]:
    """The sampler judge's references, on the prediction's seams (A1's A4 obligations).

    Members cross what ``mu`` crossed; the noise factor crosses the same basis map and
    scale, and is checked against the repetitions on ``check`` (a host sync: once per
    pass, on the first batch).
    """
    members = torch.stack(
        [
            member_to_metric_kspace(m, self._scoring_unwhitener, denom_scale, decompress, mu.device)
            for m in rung.members
        ]
    )
    factor = self._scoring_noise_factor(rung.noise_factor.to(mu.device), denom_scale)
    if check:
        if "heldout_a" not in heldout or "heldout_b" not in heldout or mask is None:
            raise RuntimeError(
                "validation.sampling.residual: the noise factor is checked against the "
                "held-out repetitions and the rung mask, and this batch carries neither."
            )
        check_noise_factor(heldout["heldout_a"], heldout["heldout_b"], mask, factor)
    return {
        "members": members,
        "mu": mu,
        "residual_free": rung.free.to(mu.device),
        "residual_gate": rung.gate_free.to(mu.device),
        "member_noise_factor": factor,
        "noise_generator": rung.noise_generator,
    }
