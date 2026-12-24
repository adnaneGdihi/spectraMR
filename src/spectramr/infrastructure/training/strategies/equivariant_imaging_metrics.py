"""Zero-filled and context metric helpers of the equivariant-imaging strategy, moved out of the ops file."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.sense_image_metrics import (
    SENSE_METRIC_NAMES,
    SENSE_TRANSFORMS,
    SENSE_WEIGHTED,
    sense_magnitudes,
    sense_scoring_pair,
)
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.physics.multicoil_ei_operator import (
    MulticoilEIOperator,
    interleaved_to_complex,
)
from spectramr.infrastructure.training.strategies.equivariant_imaging_ops import (
    network_kspace,
)
from spectramr.infrastructure.training.strategies.mixins.validation_context import flatten_like
from spectramr.infrastructure.training.strategies.mixins.validation_measurement import coil_maps
from spectramr.infrastructure.training.utils.metric_transform import (
    image_magnitude,
    kspace_rss_magnitude,
    resolve_metric_transform,
)

#: The coil-map columns a multi-coil arm is read on, graded for ``A^H y`` too.
ZF_CONTEXT_METRICS: tuple[str, ...] = ("sense_psnr", "sense_ssim", "reference_noise_corrected_mse")


#: Context entries read off the validation batch that must share ``input``'s layout.
VALIDATION_ALIGNED_KEYS: tuple[str, ...] = (
    "measured_kspace",
    "mask",
    "coil_sensitivities",
    "loss_mask",
)


def context_metric_kspace(
    output: torch.Tensor, context: dict[str, Any], multicoil: bool, emits_kspace: bool
) -> tuple[torch.Tensor, str]:
    r"""``(F S x_hat, "kspace")``: the network's output as the coil k-space Rep-BV grades.

    The repetition metrics compare coil images against a coil-k-space reference,
    and an image network emits one SENSE-combined image; scoring that image
    against the reference's RSS is the comparison no :math:`S\hat x` can win
    (#2509). The batch's maps expand it (:math:`F` alone for one coil); a k-space
    network's output already is coil k-space.
    """
    if emits_kspace:
        return output, "kspace"
    operator = MulticoilEIOperator.resolve(multicoil, context, context.get("mask"))
    return network_kspace(output, operator, emits_kspace), "kspace"


def aligned_validation_context(context: dict[str, Any], like: torch.Tensor) -> dict[str, Any]:
    """``context`` with every batch-carried tensor in ``like``'s flattened layout."""
    aligned = dict(context)
    for key in VALIDATION_ALIGNED_KEYS:
        value = aligned.get(key)
        if isinstance(value, torch.Tensor):
            aligned[key] = flatten_like(value, like, name=key)
    return aligned


def _network_input(measured: torch.Tensor, operator: MulticoilEIOperator) -> torch.Tensor:
    r""":math:`A^Hy`, formed once for the image and the context baselines of a batch."""
    return memo(
        "zero_filled_network_input",
        lambda: operator.model_input(measured),
        measured,
        operator.mask,
        operator.maps,
    )


def zero_filled_image(measured: torch.Tensor, operator: MulticoilEIOperator | None) -> torch.Tensor:
    r"""``[B, 1, H, W]`` magnitude of :math:`A^Hy`, the image the network is handed.

    The zero-filled baseline answers "did the model beat its own input?", so it is
    the adjoint the strategy applies, graded as an image: :math:`S^HF^HMy` under the
    multi-coil operator, :math:`F^Hy` for one coil (``y`` is already masked).
    """
    if operator is not None:
        return image_magnitude(_network_input(measured, operator))
    return image_magnitude(ifft2c(interleaved_to_complex(measured)))


def scoring_transform(config: Any) -> str | None:
    """The validation transform the arm's prediction is scored under, by the mixin's resolver."""
    return resolve_metric_transform(config.validation, config.metrics).name


def zero_filled_metrics(
    computer: Any,
    context: dict[str, Any],
    target: torch.Tensor,
    operator: MulticoilEIOperator | None,
    names: tuple[str, ...],
    *,
    transform: str | None = None,
    batch_data: Any = None,
) -> dict[str, float]:
    """``val_zf_<name>``: :func:`zero_filled_image` against the target, combined as the
    prediction is: under a SENSE transform both through the batch's maps, else the RSS image.

    Raises:
        ValueError: a SENSE transform without the multi-coil operator, whose
            :math:`A^Hy` is the one image the SENSE combine can grade.
    """
    measured = context.get("measured_kspace")
    if measured is None or computer is None:
        return {}
    with torch.no_grad():
        if transform in SENSE_TRANSFORMS:
            if operator is None:
                raise ValueError(
                    f"{transform} grades A^H y and this arm has no multi-coil operator."
                )
            # A^H y already carries the coil weight that the weighted transform adds.
            graded = measured if transform == SENSE_WEIGHTED else _network_input(measured, operator)
            maps = coil_maps(batch_data, graded)[0] if batch_data is not None else None
            zero_filled, reference = sense_magnitudes(
                *sense_scoring_pair(graded, target.to(graded.device), maps, metric=transform)
            )
        else:
            zero_filled = zero_filled_image(measured, operator)
            reference = kspace_rss_magnitude(target.to(zero_filled.device))
    scored = computer.compute(zero_filled, reference, only=names)
    return {f"val_zf_{name}": value for name, value in scored.items()}


def zero_filled_context_metrics(
    computer: Any,
    context: dict[str, Any],
    target: torch.Tensor,
    operator: MulticoilEIOperator | None,
    batch_data: Any,
) -> dict[str, float]:
    r"""``val_zf_<name>`` for :data:`ZF_CONTEXT_METRICS`, on the model's own footing.

    The RSS ``val_zf_*`` cannot be read against ``sense_psnr`` or the corrected MSE.
    Here :math:`A^Hy` is graded as the network's image is: the SENSE columns on the
    combined image with the batch's maps, the corrected MSE on :math:`FS\,A^Hy`.
    Only the names the arm configures are computed.
    """
    measured = context.get("measured_kspace")
    if measured is None or computer is None or operator is None or batch_data is None:
        return {}
    scored: dict[str, float] = {}
    with torch.no_grad():
        image = _network_input(measured, operator)
        target = target.to(image.device)
        sense = tuple(n for n in ZF_CONTEXT_METRICS if n in SENSE_METRIC_NAMES)
        maps = coil_maps(batch_data, image)[0]
        ctx = MetricContext(coil_maps=maps, signal_domain="image")
        scored.update(computer.compute(image, target, only=sense, context=ctx))
        kspace = network_kspace(image, operator, emits_kspace=False)
        ctx = MetricContext(coil_maps=coil_maps(batch_data, kspace)[0], signal_domain="kspace")
        rnc = ("reference_noise_corrected_mse",)
        scored.update(computer.compute(kspace, target, only=rnc, context=ctx))
    return {f"val_zf_{name}": value for name, value in scored.items()}


__all__ = [
    "VALIDATION_ALIGNED_KEYS",
    "ZF_CONTEXT_METRICS",
    "aligned_validation_context",
    "context_metric_kspace",
    "scoring_transform",
    "zero_filled_context_metrics",
    "zero_filled_image",
    "zero_filled_metrics",
]
