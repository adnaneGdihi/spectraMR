r"""Feed an unrolled network the coil-combined image it reconstructs.

An unrolled network such as ``unrolled_reconstruction`` estimates one complex image and
meets the coils only inside its data-consistency steps, through :math:`A = M F S`. Its input
is therefore :math:`A^H y` and its supervised target :math:`S^H F^H y_{full}`, both with the
batch's own maps, while validation metrics keep the multi-coil target and combine it
themselves (``output_transform: sense_magnitude``).

ESPIRiT maps fade to zero at the edge of the object, so :math:`S^H S \neq 1` there: the
adjoint dims the image and the scorer's division amplifies noise. All three therefore use
the maps scaled to unit norm on their support. Hard replacement is then the soft step at
``lambda_dc = 1`` wherever the maps have support; the two differ only outside it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved
from spectramr.infrastructure.physics.coil_sensitivity import coil_support
from spectramr.infrastructure.physics.fft_ops import apply_mask, sense_forward
from spectramr.infrastructure.training.strategies.equivariant_imaging_metrics import (
    aligned_validation_context,
)
from spectramr.infrastructure.training.strategies.mixins.reconstruction import _as_aux_mapping
from spectramr.infrastructure.training.strategies.mixins.validation_context import (
    batch_tensor,
    fold_depth,
    unfold_depth,
)
from spectramr.infrastructure.training.strategies.mixins.validation_measurement import (
    COIL_MAP_KEYS,
    coil_maps,
)
from spectramr.infrastructure.training.strategies.robust_ssdu import image_of

if TYPE_CHECKING:
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy as _Host,
    )
else:
    _Host = object

__all__ = ["SenseCombinedInputMixin", "takes_sense_combined_input", "unit_norm_maps", "with_unit_norm_maps"]


def takes_sense_combined_input(config: Any) -> bool:
    """Whether the arm's network reconstructs one image from several coils' k-space."""
    from spectramr.models.registry import get_model_capabilities, get_model_class

    if get_model_capabilities(str(config.model.model_type)) is None:
        return False
    model_cls = get_model_class(str(config.model.model_type))
    coils = (config.model.model_kwargs or {}).get("num_coils", 1)
    return bool(getattr(model_cls, "takes_sense_combined_input", False)) and int(coils) > 1


def unit_norm_maps(maps: torch.Tensor) -> torch.Tensor:
    """``maps`` with ``sum_c |S_c|^2 = 1`` on their support and zero off it; keeps the layout."""
    flat, layout = fold_depth(maps)
    norm = flat.abs().square().sum(dim=1, keepdim=True).sqrt()
    support = coil_support(flat)
    return unfold_depth(torch.where(support, flat / norm.clamp_min(1e-12), 0.0), layout)


def with_unit_norm_maps(batch: Any) -> dict[str, Any]:
    """A shallow copy of the batch whose complex coil maps are :func:`unit_norm_maps`."""
    fields = dict(_as_aux_mapping(batch))
    for key in COIL_MAP_KEYS:
        maps = batch_tensor(fields, key)
        if maps is not None and torch.is_complex(maps):
            fields[key] = unit_norm_maps(maps)
    return fields


def _complex_maps(context: dict[str, Any]) -> torch.Tensor:
    maps = context.get("coil_sensitivities")
    if maps is None or not torch.is_complex(maps):
        raise ValueError(
            "a multi-coil unrolled network needs complex coil maps to combine the coils, and "
            f"the batch carries {'none' if maps is None else maps.dtype}. Declare the "
            "`espirit_sensitivity` transform under data.processing.transforms."
        )
    return maps


class SenseCombinedInputMixin(_Host):
    """Coil combination around a strategy's generic input, target and validation hooks.

    Inert for every arm :func:`takes_sense_combined_input` answers no for.
    """

    _combines_coils: bool | None = None

    def _combining(self) -> bool:
        if self._combines_coils is None:
            self._combines_coils = takes_sense_combined_input(self.config)
            if self._combines_coils:
                self.validation_reads_context_measurement = True
                # The loader's k-space stays k-space: converting it would grade the
                # zero-filled baseline on an image read as k-space.
                self.prepares_model_input = False  # ty: ignore[invalid-attribute-access]
        return self._combines_coils

    @classmethod
    def builds_own_model_input_for(cls, config: Any) -> bool:
        return takes_sense_combined_input(config) or super().builds_own_model_input_for(config)

    @classmethod
    def converts_loader_target(cls, config: Any) -> bool:
        return takes_sense_combined_input(config) or super().converts_loader_target(config)

    @classmethod
    def standalone_infer_blocker(cls, config: Any) -> str | None:
        if takes_sense_combined_input(config):
            return (
                "this arm builds its network's coil-combined input from the batch's mask, "
                "measurement and coil maps inside the training step; infer has no such builder "
                "and would feed the file to the network as is"
            )
        return super().standalone_infer_blocker(config)

    def _combined_target(self, target: torch.Tensor, context: dict[str, Any]) -> torch.Tensor:
        """``S^H F^H y_full``, real/imag-interleaved, from the multi-coil k-space target."""
        return image_of(as_complex_coils(target, name="target"), _complex_maps(context), None)

    def _prepare_batch_context(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
    ) -> dict[str, Any]:
        context = super()._prepare_batch_context(input_batch, target_batch, **kwargs)
        if self._combining():
            # Validation serves whole volumes; the maps and mask fold to slices as the target did.
            target, _ = fold_depth(context["hr"])
            context = aligned_validation_context(context, target)
            context["coil_sensitivities"] = unit_norm_maps(_complex_maps(context))
            context["hr"] = self._combined_target(target, context)
        return context

    def _prepare_generator_inputs(
        self, batch_context: dict[str, Any], input_batch: torch.Tensor, *, validation: bool = False
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if not self._combining():
            return super()._prepare_generator_inputs(
                batch_context, input_batch, validation=validation
            )
        mask = batch_context.get("mask")
        if mask is None:
            raise ValueError(
                "a multi-coil unrolled network enforces the measurement on the sampled lines, "
                "and the batch carries no mask. Declare the undersampling block."
            )
        measured = batch_context.get("measured_kspace")
        kspace = as_complex_coils(
            input_batch if measured is None else measured, name="measured_kspace"
        )
        # The DC steps subtract y from M F S x, so y must hold no unsampled line.
        kspace = apply_mask(kspace, mask)
        context = {
            **batch_context,
            "measured_kspace": kspace,
            "use_dc": False,
            "kspace_adjoint_applied": True,
        }
        image = image_of(kspace, _complex_maps(batch_context), None)
        return super()._prepare_generator_inputs(context, image, validation=validation)

    def validation_batch_context(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, batch_data: Any
    ) -> dict[str, Any] | None:
        if not self._combining():
            return super().validation_batch_context(input_batch, target_batch, batch_data)
        if batch_data is None:
            raise ValueError("validating a multi-coil unrolled network needs the whole batch.")
        context = aligned_validation_context(
            super()._prepare_batch_context(input_batch, target_batch, batch=batch_data),
            input_batch,
        )
        context["coil_sensitivities"] = unit_norm_maps(_complex_maps(context))
        return context

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        if self._combining() and batch_data is not None:
            batch_data = with_unit_norm_maps(batch_data)
        return super().validation_step(input_batch, target_batch, batch_data=batch_data, **kwargs)

    def _compute_training_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        config: Any = None,
        current_step: int = 0,
        batch_data: Any = None,
    ) -> dict[str, float]:
        """Score ``F S x_hat`` against the multi-coil target, so both combine alike.

        The generic path would cut the target's channels to the prediction's two.
        """
        if self._combining() and self._training_metrics_due(config, current_step):
            batch_data = with_unit_norm_maps(batch_data)
            maps, _ = coil_maps(batch_data, pred)
            pred = as_interleaved(
                sense_forward(as_complex_coils(pred.detach(), name="prediction"), maps)
            )
            target, _ = fold_depth(target)  # a volume's slices are the prediction's batch
        return super()._compute_training_metrics(
            pred, target, config=config, current_step=current_step, batch_data=batch_data
        )
