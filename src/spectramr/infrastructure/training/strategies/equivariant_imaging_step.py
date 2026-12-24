"""Step bodies of :class:`EquivariantImagingStrategy`, moved out of the class file.

The functions take the strategy as ``self`` and are called by the class's methods of the same name.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.core.step0_probe import reported_sum
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.multicoil_ei_operator import (
    MulticoilEIOperator,
    interleaved_to_complex,
)
from spectramr.infrastructure.training.strategies.equivariant_imaging_band import (
    band_project,
    batch_support,
    scored_anchor,
)
from spectramr.infrastructure.training.strategies.equivariant_imaging_ops import (
    alternate_repetition_anchor,
    equivariant_imaging_branches,
    measured_anchor,
    network_image,
)


def consistency_term(
    self: Any,
    raw_output: torch.Tensor,
    x_hat: torch.Tensor,
    batch_context: dict[str, Any],
    target_batch: torch.Tensor,
    support: torch.Tensor | None,
) -> torch.Tensor:
    """The measurement anchor, one owner for the training step and validation's ``val_loss``."""
    y = batch_context["measured_kspace"]
    mask = batch_context["mask"]
    mask_c = mask if mask.is_complex() else mask.to(torch.complex64)
    mc = MulticoilEIOperator.resolve(self.multicoil_operator, batch_context, mask_c)
    forward_op = mc.forward if mc else (lambda x: mask_c * fft2c(interleaved_to_complex(x)))
    if self.measurement_target == "alternate_repetition":
        # The anchor is the declared masked_kspace_l2, at its declared weight
        # (non-negotiable 8): a YAML weight other than 1 used to be ignored.
        consistency = self._anchor_weight() * alternate_repetition_anchor(
            raw_output, target_batch, batch_context, mc, self._emits_kspace, self.env
        )
    elif self._gsure is None and (
        self.anchor_mask == "with_structural_zeros" or self.anchor_per_selected
    ):
        # The structural zeros carry y = 0 by construction, so scoring them needs no reference.
        select = mask.real if mask.is_complex() else mask
        if self.anchor_mask == "with_structural_zeros":
            assert support is not None
            select = ((select > 0) | ~support).to(select.dtype)
        select_c = select.to(torch.complex64)
        if self._emits_kspace:
            a_xhat = select_c * interleaved_to_complex(raw_output)
        else:
            sel_mc = MulticoilEIOperator.resolve(self.multicoil_operator, batch_context, select_c)
            a_xhat = (
                sel_mc.forward(x_hat) if sel_mc else select_c * fft2c(interleaved_to_complex(x_hat))
            )
        consistency = scored_anchor(
            a_xhat, interleaved_to_complex(y), select, self.anchor_per_selected
        )
    else:
        a_xhat = (
            mask_c * interleaved_to_complex(raw_output) if self._emits_kspace else forward_op(x_hat)
        )
        consistency = measured_anchor(a_xhat, interleaved_to_complex(y), self._gsure)
    return consistency


def compute_losses(
    self: Any,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    epoch: int,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    del epoch  # EI is self-supervised; no epoch-gated schedule here.
    batch_context = self._prepare_batch_context(input_batch, target_batch, **kwargs)
    y = batch_context.get("measured_kspace")
    mask = batch_context.get("mask")
    if y is None or mask is None:
        raise ValueError(
            "EquivariantImagingStrategy requires batch_context['measured_kspace'] (the "
            "undersampled y) and batch_context['mask']; EI has no fully-sampled target."
        )

    mask_c = mask if mask.is_complex() else mask.to(torch.complex64)

    mc = MulticoilEIOperator.resolve(self.multicoil_operator, batch_context, mask_c)
    forward_op = mc.forward if mc else (lambda x: mask_c * fft2c(interleaved_to_complex(x)))
    raw_outputs: list[torch.Tensor] = []

    def reconstruct(kspace: torch.Tensor) -> torch.Tensor:
        if self._consumes_kspace and torch.is_complex(kspace):
            kspace = as_interleaved(kspace)
        bc = {**batch_context, "measured_kspace": kspace, "mask": mask}
        lr_image, forward_kwargs = self._prepare_generator_inputs(bc, kspace)
        if not raw_outputs:  # x_hat's input, once per step
            keys = {"model_input"} if self._consumes_kspace else set()
            self._declare_model_input(
                {"model_input": lr_image},
                extra={"model_input_key": "model_input"},
                in_kspace_keys=keys,
                domain_exact=not self._consumes_kspace,
            )
        recon, _ = self._generate_predictions(lr_image, forward_kwargs, bc)
        raw_outputs.append(recon)
        return network_image(recon, mc, self._emits_kspace)

    ei_loss_fn = self._resolve_equivariant_loss()
    support = (
        batch_support(kwargs.get("batch"), mask)
        if self.band_limited_target or self.anchor_mask == "with_structural_zeros"
        else None
    )

    x_hat_ref: torch.Tensor | None = None
    ei_terms: list[torch.Tensor] = []
    last_g = 0
    for _ in range(max(1, self.n_group_samples)):
        # Drawn even when unused, so an alpha = 0 control consumes the stream
        # exactly as its alpha = 1 partner does.
        g = self._group.sample(self._rng)
        last_g = g
        if self.alpha == 0.0:
            continue
        x_hat, prediction, transformed = equivariant_imaging_branches(
            reconstruct, forward_op, self._group, y, g
        )
        x_hat_ref = x_hat if x_hat_ref is None else x_hat_ref
        if support is not None and self.band_limited_target:
            transformed = band_project(transformed, support)
        if mc is not None:
            # T_g carries anatomy off the maps' support, where f's output is zero
            # by construction; scoring it there is a target no network can reach.
            transformed = mc.restrict(transformed)
        context = {"transformed_recon": transformed}
        ei_terms.append(ei_loss_fn(prediction=prediction, target=target_batch, context=context))
    if ei_terms:
        equivariance = torch.stack(ei_terms).mean()
    else:
        # A zero weight must not cost a second forward, nor let 0 * NaN reach the total.
        x_hat_ref = reconstruct(y)
        equivariance = x_hat_ref.new_zeros(())
    assert x_hat_ref is not None  # loop runs at least once
    consistency = self._consistency_term(
        raw_outputs[0], x_hat_ref, batch_context, target_batch, support
    )
    total = reported_sum(  # alpha = 0 drops the detached-zero equivariance from both
        {"loss_consistency": (consistency, 1.0), "loss_equivariance": (equivariance, self.alpha)}
    )
    return {
        "g_total_loss": total,
        "loss": total,
        "loss_consistency": consistency.detach(),
        "loss_equivariance": equivariance.detach(),
        # A host int already; copying it to the device blocked on every step.
        "ei_group_element": float(last_g),
    }


def validation_loss(
    self: Any,
    target_batch: torch.Tensor,
    prediction: torch.Tensor,
    batch_context: dict[str, Any],
    batch_data: Any,
) -> torch.Tensor:
    """The training anchor on the validation measurement, not an image-vs-k-space L1."""
    if batch_context.get("measured_kspace") is None or batch_context.get("mask") is None:
        raise ValueError(
            f"{type(self).__name__}: the validation batch carries no measured_kspace/mask, "
            "so the consistency anchor cannot be evaluated."
        )
    mask = batch_context["mask"]
    needs_support = self.band_limited_target or self.anchor_mask == "with_structural_zeros"
    support = batch_support(batch_data, mask) if needs_support else None
    x_hat = network_image(prediction, self._validation_operator(batch_context), self._emits_kspace)
    return self._consistency_term(prediction, x_hat, batch_context, target_batch, support)
