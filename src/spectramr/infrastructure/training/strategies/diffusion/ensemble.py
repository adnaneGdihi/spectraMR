"""Validation ensemble helpers of DiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.config.schemas.residual_sampling import residual_mode, reverse_is_stochastic
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.diffusion.metric_merge import (
    member_to_metric_kspace,
)
from spectramr.infrastructure.training.utils.data_adapters import TorchIOAdapter


def _resolve_validation_ensemble(self, gen: Any) -> int:
    """Read ``validation.sampling.ensemble_samples`` against the RESOLVED sampler.

    The schema refuses ``ensemble_samples > 1`` unless the multi-step sampler
    is on and ``model.model_kwargs.sampler_sigma`` is declared above 0; this
    is the other half of that check, on the generator that will actually
    run. A generator built without the knob (a direct construction, a plugin)
    exposes no ``sampler_sigma``, and one at sigma 0 would return N identical
    members with a std of exactly 0 and a coverage of exactly the hit rate: a
    facade wearing a number (non-negotiable 16). Both raise.

    Logged and stamped ONCE per strategy: the cascade calls this per rung
    and per batch, and the knob does not change between them.
    """
    val = self.config.validation
    n = int(val.sampling.ensemble_samples) if val is not None else 1
    if n <= 1:
        if self.ensemble_provenance is None:
            self.ensemble_provenance = {"ensemble_samples": 1}
            self.logging_service.log_info(
                "[Ensemble] validation.sampling.ensemble_samples=1: the multi-sample "
                "ensemble is off; val_ensemble_std_mean and val_empirical_coverage "
                "are not emitted."
            )
        return 1
    sigma = getattr(gen, "sampler_sigma", None)
    if residual_mode(val.sampling) != "none":
        return self._resolve_residual_ensemble(gen, n, sigma)
    if sigma is None:
        raise ConfigurationError(
            f"validation.sampling.ensemble_samples={n}, but the resolved generator "
            f"{type(gen).__name__} exposes no sampler_sigma, so the reverse sampler "
            "cannot be shown to be stochastic. An ensemble whose members may be "
            "identical is refused rather than reported."
        )
    if not reverse_is_stochastic(sigma, val.sampling):
        raise ConfigurationError(
            f"validation.sampling.ensemble_samples={n} needs a stochastic reverse "
            f"sampler, but the resolved generator runs at sampler_sigma="
            f"{float(sigma)!r}: every member would be identical (std 0). Set "
            "model.model_kwargs.sampler_sigma > 0, or leave ensemble_samples at 1."
        )
    if not val.scoring.enable_image_metrics:
        raise ConfigurationError(
            f"validation.sampling.ensemble_samples={n} is read only by the image "
            "metrics path, and validation.scoring.enable_image_metrics is false: "
            "the N-fold sampling would run and nothing would read its spread."
        )
    if self.ensemble_provenance is None:
        k = float(val.sampling.coverage_k)
        seed = getattr(gen, "sampler_seed", None)
        self.ensemble_provenance = {
            "ensemble_samples": n,
            "coverage_k": k,
            "sampler_sigma": float(sigma),
            "sampler_seed": seed,
            "seed_offsets": list(range(n)),
        }
        self.logging_service.log_info(
            f"[Ensemble] validation draws {n} reverse samples per input "
            f"(sampler_sigma={float(sigma):.4g}, sampler_seed={seed!r}, seed "
            f"offsets 0..{n - 1}); the metrics grade the pixelwise mean, and "
            f"val_ensemble_std_mean / val_empirical_coverage (k={k:g}) are emitted "
            f"per rung. Validation costs {n}x the single-sample multistep pass."
        )
    return n


def _sample_ensemble_chunked(
    self,
    gen: Any,
    measurement: torch.Tensor,
    mask: torch.Tensor | None,
    steps: int | None,
    n_members: int,
    *,
    smaps: torch.Tensor | None = None,
    start_timestep: int | None = None,
    contrast_idx: torch.Tensor | None = None,
    reference: torch.Tensor | None = None,
    measured_lines: torch.Tensor | None = None,
    measurement_noise_sigma: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draw ``n_members`` reverse samples of one input, stacked ``[N, B, C, H, W]``.

    Member ``i`` is the chunked multistep pass with ``seed_offset=i``, so
    member 0 is exactly the single-sample reconstruction and the others
    differ only in the C6 noise stream. The outer loop is over members and
    the inner one is ``_sample_multistep_chunked``'s ``val_chunk_size`` loop,
    so peak memory stays at one chunk's activations plus the N finished
    k-space outputs (N <= 4 by schema). No host sync happens here: the
    reduction to scalars is left to ``_compute_validation_metrics``, once
    per rung.
    """
    members = [
        self._sample_multistep_chunked(
            gen,
            measurement,
            mask,
            steps,
            smaps=smaps,
            start_timestep=start_timestep,
            seed_offset=i,
            contrast_idx=contrast_idx,
            reference=reference,
            measured_lines=measured_lines,
            measurement_noise_sigma=measurement_noise_sigma,
        )
        for i in range(int(n_members))
    ]
    return torch.stack(members, dim=0)


def _ensemble_std_in_metric_domain(
    self,
    members: torch.Tensor,
    denom_scale: torch.Tensor,
    decompress: bool,
    target_for_metrics: torch.Tensor,
    val_config: Any,
    smaps: torch.Tensor | None = None,
    *,
    variance_feed: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Pixelwise sample std of the members, in the domain the metrics grade in.

    Each member crosses the SAME seams the prediction crosses on its way to
    ``pred_transformed`` -- decompress, denormalise, channel-match, the arm's
    metric transform -- so the spread is measured where the residual is
    (magnitude images on an ``ifft_magnitude`` arm), not in k-space, where a
    per-pixel interval means nothing. Bessel-corrected sample std over the N
    members (N - 1 in the denominator). ``decompress`` is the decision already
    taken on the target, so no member is judged on its own magnitude.
    """
    transformed = []
    for member in members.unbind(0):
        m = member_to_metric_kspace(
            member, self._scoring_unwhitener, denom_scale, decompress, target_for_metrics.device
        )
        m, _ = TorchIOAdapter.ensure_channel_match(m, target_for_metrics)
        # Forward maps only when present: overrides without an smaps parameter must keep working.
        maps_kw = {"smaps": smaps} if smaps is not None else {}
        m_t, _ = self._apply_metric_transforms(m, target_for_metrics, val_config, **maps_kw)
        transformed.append(m_t)
    stack = torch.stack(transformed, dim=0)
    # The held-out test pass attaches a variance writer; it reads the same metric-domain members.
    writer = vars(self).get("_test_variance_writer")
    if writer is not None and variance_feed is not None:
        writer.observe(stack, **variance_feed)
    return stack.std(dim=0)


def _ensemble_metrics(
    self,
    pred_transformed: torch.Tensor,
    target_transformed: torch.Tensor,
    ensemble_std: torch.Tensor,
) -> dict[str, float]:
    """``ensemble_std_mean`` and ``empirical_coverage`` for one rung.

    The coverage is the registered ``empirical_coverage`` metric -- the one
    owner of "fraction of residuals inside a radius", shared with the qCRC
    coverage in ``conformal_risk.py`` -- resolved through the registry and
    handed the std on a ``MetricContext``. Deliberately NOT the configured
    metrics computer: its ``only=`` is an intersection with the arm's
    ``metrics.compute``, so an arm that did not list the metric would get
    nothing while paying for N samples. Two host syncs per rung, the cost of
    one registered metric plus one scalar.
    """
    from spectramr.core.metrics.context import MetricContext
    from spectramr.core.metrics.registry import MetricsRegistry

    k = float(self.config.validation.sampling.coverage_k)
    metric = MetricsRegistry.get("empirical_coverage", k=k)
    coverage = float(
        metric(
            pred_transformed,
            target_transformed,
            context=MetricContext(ensemble_std=ensemble_std),
        )
    )
    return {
        "ensemble_std_mean": float(ensemble_std.mean()),
        "empirical_coverage": coverage,
    }


def _maybe_hallucination_metrics(
    self,
    target_batch: torch.Tensor,
    input_batch: torch.Tensor,
    timestep: torch.Tensor,
    batch_data: Any,
    kwargs: dict,
    *,
    start_timestep: int | None = None,
) -> dict:
    """Gated feature-insertion hallucination test (#3, WS1-core-03).

    Disabled by default (``validation.hallucination_test.enabled``) → zero
    impact on arms that don't opt in. When enabled, runs every
    ``interval_validations`` validation passes; a failure raises.
    """
    cfg = (
        self.config.validation.gates.hallucination_test
        if self.config.validation is not None
        else None
    )
    if cfg is None or not getattr(cfg, "enabled", False):
        return {}
    interval = max(1, int(getattr(cfg, "interval_validations", 4)))
    # Per validation pass; validation_step_count advances per batch (image logging).
    if (max(self._validation_events, 1) - 1) % interval != 0:
        return {}
    try:
        from spectramr.core.metrics.hallucination_test import run_hallucination_test

        def _predict(perturbed: torch.Tensor) -> torch.Tensor:
            pred = self._generate_validation_prediction(
                perturbed, perturbed, timestep, batch_data, kwargs, start_timestep=start_timestep
            )
            return pred if pred is not None else perturbed

        result = run_hallucination_test(
            _predict,
            target_batch,
            n_features=int(getattr(cfg, "n_features", 5)),
            method=str(getattr(cfg, "method", "feature_insertion")),
        )
        return {"val_hallucination_preservation_index": result["hallucination_preservation_index"]}
    finally:
        # ``_predict`` drives ``_generate_validation_prediction`` once per
        # perturbed feature, so the stash outlives this diagnostic with no
        # consumer. Discard on every exit path.
        self._zf_measurement = None
        self._rung_mask = None
        self._rung_measured_maps = None
        self._rung_gain_proposals = None
        self._rung_guide_proposals = None
        self._residual_rung = None
        self._calibration_rung = None
