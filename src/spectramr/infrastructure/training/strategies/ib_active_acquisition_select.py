"""Line-selection policy and rollout bodies of :class:`IBActiveAcquisitionStrategy`."""
# ruff: noqa: RUF001, RUF002

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch

from spectramr.infrastructure.training.strategies.ib_acquisition_policy import (
    centre_mask,
    ib_rollout,
    line_budget,
    noise_signal_correlation,
    variance_rollout,
)
from spectramr.infrastructure.training.strategies.ib_active_acquisition_nonlinear import (
    ib_score_nonlinear,
)

logger = logging.getLogger(__name__)

#: Advertised line-selection regimes. An unknown ``mode`` must raise
#: rather than silently default to the linear-Gaussian path (pitfall #9).
VALID_MODES: frozenset[str] = frozenset({"linear_gaussian", "nonlinear"})


def select_next_line(
    observed_mask: torch.Tensor,
    current_estimate: torch.Tensor,
    *,
    posterior_cov_inv: torch.Tensor | None = None,
    noise_var: float | torch.Tensor = 1.0,
    beta: float = 1.0,
    mode: str = "linear_gaussian",
    score_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> int:
    """Score every unobserved line and return the argmax.

    This is a *fast* implementation of the linear-Gaussian closed form
    L_IB(ℓ) = ½ log det(I + Σ_X|Y_obs A_ℓᵀ Σ_N,ℓ⁻¹ A_ℓ)
            − β · ½ log det(I + Σ_N,ℓ⁻¹).

    Args:
        observed_mask: 1-D bool tensor of shape [H] marking acquired
            phase-encode lines.
        current_estimate: Last reconstruction (its last dimension sizes
            the default identity prior in the linear-Gaussian path).
        posterior_cov_inv: Posterior precision Σ_X|Y_obs⁻¹ for the
            current observed state. If None, defaults to the
            identity — the score then reduces to a no-prior baseline.
        noise_var: Noise variance sigma_N^2: a scalar, or one value per line
            (``[H]``), which makes the β term differ between lines.
        beta: IB tradeoff.

    Returns:
        Integer index ``ℓ★`` of the unobserved line to acquire.
    """
    unobserved_mask = ~observed_mask.bool()
    unobserved = unobserved_mask.nonzero(as_tuple=False).squeeze(-1)
    if unobserved.numel() == 0:
        return 0
    d = current_estimate.shape[-1] if posterior_cov_inv is None else posterior_cov_inv.shape[-1]
    # Default to identity prior for tractability.
    if posterior_cov_inv is None:
        posterior_cov_inv = torch.eye(d, device=current_estimate.device)

    # No silent fallthrough: an unknown mode must raise here rather than
    # quietly running the linear-Gaussian branch (pitfall #9).
    if mode not in VALID_MODES:
        msg = f"select_next_line: unknown mode {mode!r}; expected one of {sorted(VALID_MODES)}."
        raise ValueError(msg)

    if mode == "nonlinear":
        if score_fn is None:
            raise ValueError(
                "IB nonlinear-mode line selection requires a callable score_fn "
                "(typically the diffusion model's ∇log p_σ(x))."
            )
        # Solve sigma_inv x = I to obtain the posterior covariance
        # diagonal; for diagonal-dominant precision matrices the linear
        # solve is well-conditioned.
        try:
            sigma_post = torch.linalg.solve(
                posterior_cov_inv,
                torch.eye(d, device=posterior_cov_inv.device),
            )
        except RuntimeError as exc:
            logger.warning(
                "IB nonlinear posterior solve failed (%s); falling back to "
                "identity posterior covariance — the IB score loses its "
                "prior signal for this step.",
                exc,
            )
            sigma_post = torch.eye(d, device=posterior_cov_inv.device)
        scores = ib_score_nonlinear(
            score_fn=score_fn,
            current_estimate=current_estimate,
            candidate_lines=unobserved_mask,
            sigma_post=sigma_post,
            noise_var=noise_var,
            beta=beta,
        )
        best_idx = int(unobserved[scores.argmax()].item())
        return best_idx

    # ---- linear-Gaussian path (default) ---------------------- #
    # Diagonal of Σ_post is needed for the per-line determinant
    # update. We get it by one linear solve (Woodbury-equivalent on
    # the dense form); for very large d the caller should pass a
    # pre-computed factorisation via ``posterior_cov_inv``.
    try:
        diag = torch.linalg.solve(
            posterior_cov_inv,
            torch.eye(d, dtype=posterior_cov_inv.dtype, device=posterior_cov_inv.device),
        ).diagonal()
    except RuntimeError as exc:
        logger.warning(
            "IB linear-Gaussian posterior solve failed (%s); falling back "
            "to a no-prior identity diagonal — the IB score loses its prior "
            "signal for this step.",
            exc,
        )
        diag = torch.ones(d, device=current_estimate.device)
    noise = torch.as_tensor(noise_var, dtype=diag.dtype, device=diag.device)
    log_det = 0.5 * torch.log(torch.clamp(1.0 + diag / (noise + 1e-12), min=1e-12))
    # beta-weighted line cost 1/2 log(1 + 1/sigma_N,l^2): constant unless the noise varies per line.
    cost = beta * 0.5 * torch.log1p(1.0 / (noise + 1e-12))
    if cost.ndim:
        cost = cost[unobserved]
    scores = log_det[unobserved] - cost
    best_idx = int(unobserved[scores.argmax()].item())
    return best_idx


def rollout_masks(self: Any, width: int) -> dict[str, torch.Tensor]:
    """The prior-driven policy masks; rebuilt whenever the prior or the width changes."""
    key = (width, self.line_prior.rows)
    if self._policy_masks is not None and self._policy_key == key:
        return self._policy_masks
    total, centre = line_budget(width, self.acceleration, self.center_fraction)
    masks: dict[str, torch.Tensor] = {}
    if self.line_prior.seen:
        cov, noise = self.line_prior.covariance_and_noise()
        if cov.shape[-1] != width:
            raise ValueError(
                f"IB line prior was learned on {cov.shape[-1]} phase-encode lines; the "
                f"validation batch has {width}."
            )
        seed = centre_mask(width, centre)
        masks["ib"] = ib_rollout(cov, noise, seed, total, self.beta, self.select_next_line)
        masks["variance"] = variance_rollout(cov, noise, seed, total)
        self._noise_signal_corr = noise_signal_correlation(cov, noise)
    elif not self._missing_prior_reported:
        self._missing_prior_reported = True
        logger.warning(
            "[ib_active_acquisition] validation before any training step: the line prior "
            "is empty, so val_ib_* and val_variance_* are not reported for this pass."
        )
    self._policy_masks, self._policy_key = masks, key
    return masks
