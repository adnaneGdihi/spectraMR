"""The PINN sensitivity step: its inputs, its coil images and its gradient-balanced objective."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.physics.fft_ops import _to_complex, ifft2c
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.blocks.siren_inr import kspace_coordinate_grid
from spectramr.models.generators.siren_pinn import get_last_shared_layer
from spectramr.models.losses.computers.base import LossOutput

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs, StepContext
from .engine.terms import Term


def measured_inputs(strategy: Any, step: TrainingStepInput) -> PreparedInputs:
    """The coordinate grid, beside the first sample's k-space scaled by its RSS peak."""
    kspace = read_batch_field(step.batch, "measured_kspace")
    mask = read_batch_field(step.batch, "mask")
    if kspace is None or mask is None:
        raise ValueError(
            "pinn requires batch['measured_kspace'] and batch['mask'] (the acquired data and "
            "its sampling pattern); the loader published "
            f"measured_kspace={'present' if kspace is not None else 'absent'}, "
            f"mask={'present' if mask is not None else 'absent'}."
        )
    kspace = _to_complex(kspace)
    # [B, coils, H, W]: take the first sample on the LEADING axis, never the last (W).
    while kspace.dim() > 3:
        kspace = kspace[0]
    if kspace.shape[0] != strategy.num_coils:
        raise ValueError(
            f"pinn: the network emits {strategy.num_coils} coil maps but the measurement carries "
            f"{kspace.shape[0]} coils; set model_kwargs.out_features to twice the "
            "coil count (data.coils.num_virtual_coils)."
        )
    mask = mask.squeeze()
    while mask.dim() > 2:
        mask = mask[0]

    rsos = torch.sqrt(torch.sum(torch.abs(ifft2c(kspace)) ** 2, dim=0, keepdim=True))
    scale = torch.max(rsos)
    if kspace.shape[-2:] != (strategy.H, strategy.W):
        strategy.H, strategy.W = kspace.shape[-2:]
        strategy.coords_full = kspace_coordinate_grid(strategy.H, strategy.W, strategy.device)
    context = {"kspace": kspace / scale, "mask": mask, "magnitude": (rsos / scale).squeeze(0)}
    return PreparedInputs(strategy.coords_full.clone().detach(), batch_context=context)


def coil_images(strategy: Any, prepared: PreparedInputs) -> Prediction:
    """``[1, coils, H, W]`` coil images: the predicted maps times the RSS magnitude."""
    real, imag = strategy.model(prepared.model_input)
    magnitude = prepared.batch_context["magnitude"].flatten().view(-1, 1)
    images = (torch.complex(real, imag) * magnitude).T
    images = images.view(strategy.num_coils, strategy.H, strategy.W)
    return Prediction(images[None], intermediates=[real, imag])


def measured_pair(prepared: PreparedInputs, prediction: Prediction) -> LossInputs:
    """The coil images against the measured k-space; the data-consistency loss applies the FFT."""
    context = prepared.batch_context
    mask = context["mask"][None, None]
    return LossInputs(prediction.output, context["kspace"][None], kwargs={"mask": mask})


class GradientBalancedLoss:
    """Data consistency plus the PDE residual, whose weight balances the two gradients.

    One computer owns both: the weight (Wang et al., ICML 2021) is read from the gradients of
    the other two values in the middle of the step, which a loss term cannot declare.
    """

    def __init__(self, strategy: Any) -> None:
        self._strategy = strategy

    def compute(
        self, pred: torch.Tensor, target: torch.Tensor, epoch: int, mask: torch.Tensor, **_: Any
    ) -> LossOutput:
        owner = self._strategy
        dc = owner._live_weight("pinn_dc", owner.lambda_dc) * owner.dc_criterion(pred, target, mask)
        if epoch < owner.warmup_epochs:  # anchor on the data first
            pde = weight = torch.tensor(0.0, device=owner.device)
            total = dc
        else:
            pde = self._pde_residual()
            weight = self._balanced_weight(dc, pde)
            total = dc + weight * pde
        return LossOutput(
            total=total, components={"dc_loss": dc, "pde_loss": pde, "lambda_pde": weight}
        )

    def _pde_residual(self) -> torch.Tensor:
        """The residual on random collocation points: the full-grid Laplacian does not fit."""
        owner = self._strategy
        idx = torch.randperm(owner.H * owner.W, device=owner.device)
        idx = idx[: owner.pinn_cfg.collocation_points]
        coords = owner.coords_full[idx].clone().detach().requires_grad_(True)
        return owner.pde_criterion(*owner.model(coords), coords)

    def _balanced_weight(self, dc: torch.Tensor, pde: torch.Tensor) -> torch.Tensor:
        """Largest data gradient over the running mean PDE gradient, capped; detached."""
        owner = self._strategy
        shared = get_last_shared_layer(owner.model)
        grad_dc = torch.autograd.grad(dc, shared, retain_graph=True)[0]
        grad_pde = torch.autograd.grad(pde, shared, retain_graph=True)[0]
        mean_pde = torch.mean(torch.abs(grad_pde)).detach()
        if owner.ema_grad_pde is None:
            owner.ema_grad_pde = mean_pde
        else:
            alpha = owner.alpha_ema
            owner.ema_grad_pde = alpha * owner.ema_grad_pde + (1 - alpha) * mean_pde
        weight = torch.max(torch.abs(grad_dc)).detach() / (owner.ema_grad_pde + 1e-8)
        cap = owner._declared_pde_cap
        if cap is None:
            cap = owner._live_weight("pde", owner.lambda_pde_max)
        return torch.clamp(weight, max=cap).detach()


def prior_terms(strategy: Any) -> tuple[LossTerm, ...]:
    """The unit-norm and total-variation priors on the full-grid maps, each logged raw."""
    lambda_tv = strategy._live_weight("magnitude_tv", strategy.lambda_tv)

    def norm(ctx: StepContext) -> torch.Tensor:
        return strategy.norm_criterion(*(ctx.prediction.intermediates or ()))

    def tv(ctx: StepContext) -> torch.Tensor:
        if lambda_tv <= 0:
            return torch.tensor(0.0, device=strategy.device)
        shape = (strategy.H, strategy.W)
        return strategy.tv_criterion(*(ctx.prediction.intermediates or ()), shape=shape)

    lambda_norm = strategy._live_weight("unit_norm_coil", strategy.lambda_norm)
    return (Term("norm_loss", norm, lambda_norm), Term("tv_loss", tv, lambda_tv))
