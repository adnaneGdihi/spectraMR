"""The R5 PAC-Bayes certificate payload: McAllester bound with Gaussian Q around w_Q and P around w_P."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.calibration.cohort import (
    batch_size,
    batch_to_device,
    subject_ids,
    unpack_calibration_pair,
)
from spectramr.infrastructure.calibration.pac_bayes_certificate import PACBayesCertificate
from spectramr.infrastructure.calibration.pac_bayes_kl import (
    gibbs_per_image_loss,
    group_draws,
    resolve_kl_estimator,
)


def pac_bayes_payload(
    model: torch.nn.Module,
    prior: Mapping[str, torch.Tensor],
    batches: list[Any],
    *,
    delta: float,
    mc_delta: float,
    tv_tolerance_tau: float,
    loss_bound_M: float,  # noqa: N803
    kl_estimator: str,
    posterior_sigma: float,
    prior_sigma: float,
    num_mc_samples: int,
    risk_loss: str,
    loss_out_of_range: str,
    independence_unit: str,
    seed: int,
    device: torch.device | str,
    checkpoint_path: str,
    prior_checkpoint_path: str,
) -> dict[str, Any]:
    """Estimate KL(Q||P) and the Gibbs risk of ``model`` (already holding w_Q) and certify; every knob stamped.

    Host-side once per run; ``num_mc_samples`` weight-perturbed forward passes per batch under no_grad.
    """
    posterior = dict(unwrap_model(model).named_parameters())
    kl, n_params, distance = resolve_kl_estimator(kl_estimator)(
        posterior, prior, posterior_sigma=posterior_sigma, prior_sigma=prior_sigma
    )

    def predict(batch: Any, net: Any) -> tuple[Any, Any]:
        return unpack_calibration_pair(batch_to_device(batch, device), net)

    gibbs = gibbs_per_image_loss(
        model,
        batches,
        predict,
        risk_loss=risk_loss,
        posterior_sigma=posterior_sigma,
        n_mc_samples=num_mc_samples,
        seed=seed,
        loss_bound=loss_bound_M,
        out_of_range=loss_out_of_range,
    )
    ids = None
    if independence_unit == "subject":
        ids = [sid for b in batches for sid in subject_ids(b, batch_size(b))]
    draws = group_draws(gibbs.per_image, ids)
    # The bound needs E_Q[L_hat]; the MC mean gets a Hoeffding term at mc_delta.
    mc_mean = sum(draws) / len(draws)
    mc_term = loss_bound_M * math.sqrt(math.log(1.0 / mc_delta) / (2 * num_mc_samples))
    cert = PACBayesCertificate(
        delta=delta - mc_delta, loss_bound_M=loss_bound_M, tv_tolerance=tv_tolerance_tau
    )
    payload = cert.certify(mc_mean + mc_term, kl, len(draws)).to_dict()
    payload.update(
        delta_total=delta,
        mc_delta=mc_delta,
        mc_risk_mean=mc_mean,
        mc_hoeffding_term=mc_term,
        kl_estimator=kl_estimator,
        posterior_sigma=posterior_sigma,
        prior_sigma=prior_sigma,
        n_parameters=n_params,
        weight_distance_l2=distance,
        n_mc_samples=num_mc_samples,
        mc_seed=seed,
        mc_standard_error=gibbs.mc_standard_error,
        risk_loss=risk_loss,
        loss_out_of_range=loss_out_of_range,
        n_losses_truncated=gibbs.n_truncated,
        independence_unit=independence_unit,
        n_samples_scored=len(gibbs.per_image),
        checkpoint_path=str(checkpoint_path),
        prior_checkpoint_path=str(prior_checkpoint_path),
    )
    return payload
