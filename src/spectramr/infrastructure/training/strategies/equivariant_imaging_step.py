"""Step bodies of :class:`EquivariantImagingStrategy`.

The functions take the strategy as ``self`` and are called by the class's methods of the same name.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.multicoil_ei_operator import (
    MulticoilEIOperator,
    interleaved_to_complex,
)
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.column_report import ColumnsReport
from spectramr.infrastructure.training.strategies.engine.parts import (
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.protocols import LossTerm, StepReporter
from spectramr.infrastructure.training.strategies.engine.terms import Term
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
from spectramr.infrastructure.training.strategies.listed_loss_build import listed_loss


def consistency_term(
    self: Any,
    raw_output: torch.Tensor,
    x_hat: torch.Tensor,
    batch_context: dict[str, Any],
    target_batch: torch.Tensor,
    support: torch.Tensor | None,
) -> torch.Tensor:
    """The unweighted measurement anchor of the training step and validation's ``val_loss``."""
    y = batch_context["measured_kspace"]
    mask = batch_context["mask"]
    mask_c = mask if mask.is_complex() else mask.to(torch.complex64)
    mc = MulticoilEIOperator.resolve(self.multicoil_operator, batch_context, mask_c)
    forward_op = mc.forward if mc else (lambda x: mask_c * fft2c(interleaved_to_complex(x)))
    if self.measurement_target == "alternate_repetition":
        consistency = alternate_repetition_anchor(
            raw_output,
            target_batch,
            batch_context,
            mc,
            self._emits_kspace,
            listed_loss(self, "masked_kspace_l2"),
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


def step_inputs(self: Any, step: TrainingStepInput) -> PreparedInputs:
    """The measurement, and the group elements drawn for this step."""
    batch_context = self._prepare_batch_context(step.input_batch, step.target_batch, **step.extras)
    y = batch_context.get("measured_kspace")
    mask = batch_context.get("mask")
    if y is None or mask is None:
        raise ValueError(
            "EquivariantImagingStrategy requires batch_context['measured_kspace'] (the "
            "undersampled y) and batch_context['mask']; EI has no fully-sampled target."
        )
    support = (
        batch_support(step.extras.get("batch"), mask)
        if self.band_limited_target or self.anchor_mask == "with_structural_zeros"
        else None
    )
    return PreparedInputs(
        y,
        batch_context={
            "target": step.target_batch,
            "context": batch_context,
            "support": support,
            # Drawn even when unused, so an alpha = 0 control consumes the stream
            # exactly as its alpha = 1 partner does.
            "group_elements": [
                self._group.sample(self._rng) for _ in range(max(1, self.n_group_samples))
            ],
        },
    )


def step_prediction(self: Any, prepared: PreparedInputs) -> Prediction:
    """``f(y)``; ``intermediates`` is its image, then one (branch, transformed) pair per element."""
    y = prepared.model_input
    batch_context = prepared.batch_context["context"]
    support = prepared.batch_context["support"]
    mask = batch_context["mask"]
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

    if self.alpha == 0.0:
        # A zero weight must not cost a second forward, nor let 0 * NaN reach the total.
        x_hat = reconstruct(y)
        return Prediction(raw_outputs[0], intermediates=[x_hat])
    images: list[torch.Tensor] = []
    for g in prepared.batch_context["group_elements"]:
        x_hat, prediction, transformed = equivariant_imaging_branches(
            reconstruct, forward_op, self._group, y, g
        )
        if support is not None and self.band_limited_target:
            transformed = band_project(transformed, support)
        if mc is not None:
            # T_g carries anatomy off the maps' support, where f's output is zero
            # by construction; scoring it there is a target no network can reach.
            transformed = mc.restrict(transformed)
        images += [prediction, transformed] if images else [x_hat, prediction, transformed]
    return Prediction(raw_outputs[0], intermediates=images)


def equivariance_term(self: Any, ctx: StepContext) -> torch.Tensor:
    """The mean equivariance loss over the drawn elements; 0 for the alpha = 0 control."""
    x_hat, *branches = ctx.prediction.intermediates
    if not branches:
        return x_hat.new_zeros(())
    loss_fn = self._resolve_equivariant_loss()
    return torch.stack(
        [
            loss_fn(
                prediction=prediction,
                target=ctx.step.target_batch,
                context={"transformed_recon": transformed},
            )
            for prediction, transformed in zip(branches[::2], branches[1::2], strict=True)
        ]
    ).mean()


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
    anchor = self._consistency_term(prediction, x_hat, batch_context, target_batch, support)
    return self._live_loss_weight(self._anchor_loss) * anchor


def own_terms(self: Any) -> tuple[LossTerm, ...]:
    """The measurement anchor, and the equivariance penalty at ``alpha`` (monitored at 0)."""
    return (
        Term("loss_consistency", lambda ctx: _step_consistency(self, ctx), self._anchor_loss),
        Term("loss_equivariance", lambda ctx: equivariance_term(self, ctx), self.alpha or None),
    )


def _step_consistency(self: Any, ctx: StepContext) -> torch.Tensor:
    context = ctx.prepared.batch_context
    return self._consistency_term(
        ctx.prediction.output,
        ctx.prediction.intermediates[0],
        context["context"],
        ctx.step.target_batch,
        context["support"],
    )


def step_reporters(self: Any) -> tuple[StepReporter, ...]:
    """The last drawn group element, a host number: a tensor copy would block on every step."""
    group = "group_elements"
    return (
        ColumnsReport(lambda c: {"ei_group_element": float(c.prepared.batch_context[group][-1])}),
    )
