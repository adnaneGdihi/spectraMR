"""The cascade of ``unrolled_reconstruction``: learned regularisation and data consistency in turn,
run whole by the generator or in part by a pipeline stage."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from spectramr.infrastructure.physics.solver_slot import slot_inputs, slot_step
from spectramr.models.blocks.pipeline_stages import CascadeStage, Payload, cascade_at

__all__ = ["UnrolledStage", "cascade", "check_coils", "enter", "joint_channels"]


def check_coils(
    num_coils: int,
    kspace: torch.Tensor,
    maps: torch.Tensor | None,
    model: str = "unrolled_reconstruction",
) -> None:
    """Refuse k-space whose coil count ``num_coils`` does not name (shape-only, no sync).

    Without maps the operator is ``A = M F`` on one coil and has no combine.
    """
    coils = kspace.shape[1] if torch.is_complex(kspace) else kspace.shape[1] // 2
    if coils != num_coils or (maps is not None and maps.shape[-3] != coils):
        raise ValueError(
            f"{model} declares num_coils={num_coils}, but data "
            f"consistency received {coils}-coil k-space and maps "
            f"{None if maps is None else tuple(maps.shape)}."
        )
    if coils > 1 and maps is None:
        raise ValueError(f"{coils}-coil data consistency needs sensitivity_maps to combine.")


def enter(
    owner: nn.Module,
    x: torch.Tensor,
    kspace_measured: torch.Tensor | None,
    mask: torch.Tensor | None,
    sensitivity_maps: torch.Tensor | None,
) -> Payload:
    """The initial reconstruction. Payload: ``(estimate, kspace, mask, maps)``."""
    # A half-supplied pair would silently skip every DC step.
    if (kspace_measured is None) != (mask is None):
        raise ValueError(
            "data consistency needs both kspace_measured and mask; got only "
            f"{'kspace_measured' if mask is None else 'mask'}."
        )
    return (owner.initial_recon(x), kspace_measured, mask, sensitivity_maps)


def joint_channels(channels: int, joint_images: int | None) -> int:
    """Channels of a regulariser that sees ``joint_images`` images of ``channels`` at once."""
    if joint_images is None:
        return channels
    if isinstance(joint_images, bool) or not isinstance(joint_images, int) or joint_images < 2:
        raise ValueError(f"joint_images must be an int >= 2 or null, got {joint_images!r}")
    return channels * joint_images


def _regularised(block: nn.Module, x: torch.Tensor, images: int | None) -> torch.Tensor:
    """``block`` on every row of ``x``, or on ``images`` adjacent rows as one item's channels."""
    if images is None:
        return block(x)
    if x.shape[0] % images:
        raise ValueError(
            f"joint_images: {images} does not divide the {x.shape[0]} images of the batch"
        )
    return block(x.reshape(-1, images * x.shape[1], *x.shape[2:])).reshape(x.shape)


def cascade(owner: nn.Module, cascades: range, payload: Payload) -> Payload:
    """Learned regularisation, then soft data consistency when k-space is present."""
    x, kspace_measured, mask, sensitivity_maps = payload
    solver = getattr(owner, "data_consistency", None)
    if solver is not None:
        inputs = slot_inputs(kspace_measured, mask, sensitivity_maps)
        check_coils(owner.num_coils, inputs[0], sensitivity_maps)  # ty: ignore[invalid-argument-type]
    for i in cascades:
        update = _regularised(cascade_at(owner.regularization_blocks, i), x, owner.joint_images)
        x = x + update if owner.residual else update
        if solver is not None:
            x = slot_step(solver, x, inputs)
        elif kspace_measured is not None and mask is not None:
            dc_layer = cascade_at(owner.dc_layers, i)
            check_coils(owner.num_coils, kspace_measured, sensitivity_maps)  # ty: ignore[invalid-argument-type]
            dc_layer.A.set_coil_sensitivities(sensitivity_maps)
            dc_layer.A.set_mask(mask)
            x = dc_layer(x, kspace_measured)
    return (x, *payload[1:])


class UnrolledStage(CascadeStage):
    """Payload: ``(estimate, kspace_measured, mask, sensitivity_maps)``."""

    def __init__(
        self, cascades: range, *, num_coils: int, residual: bool,
        joint_images: int | None = None, **kwargs: Any,
    ) -> None:  # fmt: skip
        super().__init__(cascades, **kwargs)
        self.num_coils = num_coils
        self.residual = residual
        self.joint_images = joint_images

    def _enter(
        self,
        x: torch.Tensor,
        kspace_measured: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
    ) -> Payload:
        return enter(self, x, kspace_measured, mask, sensitivity_maps)

    def _cascade(self, payload: Payload) -> Payload:
        return cascade(self, self.cascades, payload)

    def _exit(self, payload: Payload) -> torch.Tensor:
        return self.output_activation(payload[0])
