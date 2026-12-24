"""MRF k-space + posterior-inference strategies — §§1 and 2.

* :class:`SpatiotemporalMRFReconStrategy`
  (``spatiotemporal_mrf_recon``) — 4D Beltrami SFC over spiral
  ``(k_x, k_y, t)`` MRF acquisitions. Reuses
  :class:`SeparableBeltrami4DSolver`.
* :class:`RiemannianMRFDiffusionStrategy`
  (``riemannian_mrf_diffusion``) — Riemannian DSM on the
  Bloch parameter manifold. Score is provided by
  ``mrf_tangent_score``; the manifold is the 5-D
  :class:`BlochMRFManifold`.

References:
    [1] Ma et al., "Magnetic resonance fingerprinting", *Nature*,
        495, 2013.
    [11] Amari & Nagaoka, *Methods of Information Geometry*, AMS, 2000.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.manifolds.bloch_mrf_manifold import (
    BlochMRFManifold,
    cayley_hilbert_chart,
    inverse_cayley_hilbert_chart,
)
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.loss_folding import (
    declared_loss_weights,
    scheduled_overrides,
)
from spectramr.infrastructure.training.strategies.loss_folding_apply import (
    fold_builder_image_losses,
)
from spectramr.models.capabilities import StrategyCapabilities

logger = logging.getLogger(__name__)


def _inline_weight(declared: dict[str, float], name: str, spelling: str, owner: str) -> float:
    """The declared weight of an inline term; an undeclared term cannot be weighted."""
    weight = declared.get(name)
    if weight is None:
        raise ValueError(
            f"{owner} computes an inline {spelling} term whose weight lives on "
            f"losses.image_losses: declare `- {{name: {spelling}, weight: <w>}}`."
        )
    return float(weight)


class SpatiotemporalMRFReconStrategy(BaseTrainingStrategy):
    """4D Beltrami SFC for spiral MRF reconstruction.

    Treats ``input_batch[B, C, T, H, W]`` as the spiral MRF data and
    produces a parameter map ``[B, P, H, W]`` (P = 3 by default for
    (T1, T2, M0)). No Beltrami solver is wired: the loss is the L1
    parameter-map fidelity, and a declared Beltrami weight raises.
    """

    capabilities = StrategyCapabilities(
        paradigm="spatiotemporal_mrf_recon",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    #: Validation is one ``generator(x)`` forward graded as an image, which this family runs.
    inference_family: ClassVar[str | None] = "reconstruction"

    #: The L1 parameter-map fidelity is inline; every other declared image loss folds onto
    #: the same (recon, target) pair.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True
    empty_loss_stack_is_design: ClassVar[bool] = True

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        _inline_weight(declared_loss_weights(self.config), "l1", "l1", type(self).__name__)
        # Typed sub-block (pitfall #15: read validated typed fields + stamp).
        # Previously read via getattr against the extra="allow" dict, which
        # silently returned the defaults for a supplied YAML block.
        cfg = getattr(self.config.training, "spatiotemporal_mrf_recon", None)
        self.lambda_mu = float(cfg.lambda_mu) if cfg is not None else 0.01
        self.lambda_nu = float(cfg.lambda_nu) if cfg is not None else 0.01
        if self.lambda_mu > 0.0 or self.lambda_nu > 0.0:
            raise ValueError(
                f"{type(self).__name__}: lambda_mu={self.lambda_mu:g}, lambda_nu={self.lambda_nu:g} "
                "declare a Beltrami regulariser, but no Beltrami solver or coefficient producer "
                "is wired (the former mu/nu were 0.05 surrogates of the output, zero for 4-D "
                "input). Set training.spatiotemporal_mrf_recon.lambda_mu and lambda_nu to 0.0."
            )

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del epoch
        recon = self.generator_model(input_batch)
        recon_loss = F.l1_loss(recon, target_batch)
        total = self._live_loss_weight("l1") * recon_loss
        out = {
            "g_total_loss": total,
            "stmrf_param_fidelity": recon_loss.detach(),
        }
        aux = fold_builder_image_losses(
            getattr(self.env, "losses", None),
            self._weight_table,
            scheduled_overrides(self),
            recon,
            target_batch,
            out,
            inline_managed=self.inline_losses,
            iteration=resolve_loop_iteration(self),
        )
        if aux is not None:
            out["g_total_loss"] = total + aux
        return out


class RiemannianMRFDiffusionStrategy(BaseTrainingStrategy):
    """Riemannian DSM on the Bloch parameter manifold (MRF §2).

    Forward noising: chart-space Brownian motion. Reverse: tangent
    score computed by ``mrf_tangent_score`` and integrated by the
    manifold's exp map. Training loss is chart-space DSM since the
    Cayley-Hilbert chart is conformal at the centre and the chart
    Euclidean metric is a first-order approximation to the Fisher
    metric there.
    """

    capabilities = StrategyCapabilities(
        paradigm="riemannian_mrf_diffusion",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "Its generator is a score network over tissue parameters and no sampler is "
        "defined."
    )

    # Training's generator call is not the one the default validation step makes (see base.py).
    default_validation_mirrors_training: ClassVar[bool] = False

    validation_output_is_image: ClassVar[bool] = False
    #: The objective is the chart-space DSM MSE, weighted by its ``mse`` entry; the pair is
    #: (score, target score), so no image loss is folded on top.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l2"})
    folds_image_losses: ClassVar[bool | None] = False

    def __init__(self, env: TrainingEnvironment, **kwargs: Any) -> None:
        super().__init__(env=env, **kwargs)
        _inline_weight(declared_loss_weights(self.config), "l2", "l2", type(self).__name__)
        cfg = getattr(self.config.training, "riemannian_mrf_diffusion", None)
        self.sigma_min = float(cfg.sigma_min) if cfg is not None else 1e-2
        self.sigma_max = float(cfg.sigma_max) if cfg is not None else 1.0
        logger.info(
            "RiemannianMRFDiffusionStrategy (source=%s): sigma_min=%.4g, sigma_max=%.4g",
            "config" if cfg is not None else "defaults",
            self.sigma_min,
            self.sigma_max,
        )
        self.manifold = BlochMRFManifold()

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del epoch
        if target_batch.shape[-1] != 5:
            raise ValueError("RiemannianMRFDiffusionStrategy expects [..., 5] Bloch params")
        device = target_batch.device
        b = target_batch.shape[0]
        log_lo, log_hi = (
            torch.full((), self.sigma_min, device=device).log(),
            torch.full((), self.sigma_max, device=device).log(),
        )
        sigma = (log_lo + torch.rand(b, device=device) * (log_hi - log_lo)).exp()
        z_clean = cayley_hilbert_chart(target_batch)
        noise = torch.randn_like(z_clean)
        z_noisy = z_clean + sigma.view(-1, 1) * noise
        theta_noisy = inverse_cayley_hilbert_chart(z_noisy)
        fingerprint = kwargs.get("fingerprint")
        if fingerprint is None:
            fingerprint = read_batch_field(self._resolve_legacy_batch(input_batch, kwargs), "fingerprint")
        if fingerprint is None:
            raise ValueError(
                "RiemannianMRFDiffusionStrategy requires a 'fingerprint' key on "
                "the batch; none was supplied. This used to be "
                "kwargs.get('fingerprint'), which passes None and turns the "
                "strategy into an UNCONDITIONAL Riemannian score model on Bloch "
                "parameters -- a reasonable model, but not fingerprinting, and "
                "the fingerprint conditioning is the entire thing that "
                "distinguishes MRF from generic quantitative parameter "
                "modelling (#347). The loss stayed finite and "
                "riemannian_mrf_dsm decreased smoothly the whole time, and "
                "MRFTangentScore's fingerprint encoder (fp_mamba / fp_proj) "
                "collected zero gradient for the entire run.\n"
                "No producer emits this key today: nothing under data/ writes "
                "'fingerprint', and the cluster's NIST-MRF in-vivo data is "
                "parameter maps (MAP_MASKED), not fingerprint time-series. So "
                "this raises rather than degrading -- if unconditional "
                "operation is wanted it should be a declared config mode, not "
                "an accident of a missing dict key."
            )
        self._declare_model_input(
            {"theta_noisy": theta_noisy, "sigma": sigma},
            extra={"model_input_key": "theta_noisy"},
        )
        score = self.generator_model(theta_noisy, sigma, fingerprint)
        target_score = -noise / sigma.view(-1, 1).clamp_min(1e-6)
        loss = F.mse_loss(score, target_score)
        return {
            "g_total_loss": self._live_loss_weight("l2") * loss,
            "riemannian_mrf_dsm": loss.detach(),
        }


__all__ = [
    "RiemannianMRFDiffusionStrategy",
    "SpatiotemporalMRFReconStrategy",
]
