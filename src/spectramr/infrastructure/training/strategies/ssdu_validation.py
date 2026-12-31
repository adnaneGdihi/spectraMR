"""SSDU validation helpers, split out of ``ssdu_strategy``.

``SSDUReconstructionStrategy.validation_step`` / ``_validation_forward`` stay in the
class body and delegate here with the strategy as ``strategy``.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.coil_sensitivity import coil_support
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator
from spectramr.infrastructure.training.strategies.equivariant_imaging_metrics import (
    scoring_transform,
    zero_filled_context_metrics,
    zero_filled_metrics,
)
from spectramr.infrastructure.training.strategies.rng_streams import (
    validation_sample_generators,
)
from spectramr.infrastructure.training.strategies.robust_ssdu import (
    image_of,
    kspace_of,
    noisier2noise_correct,
)
from spectramr.infrastructure.training.strategies.ssdu_objective import ssdu_objective


def ssdu_zero_filled_metrics(
    strategy: Any, context: dict[str, Any], target_batch: torch.Tensor, batch_data: Any
) -> dict[str, float]:
    """The ``val_zf_*`` metrics on the batch's own measurement, mask and maps."""
    metrics: dict[str, float] = {}
    _, acquired, maps = strategy._measurement(context)
    operator = (
        MulticoilEIOperator(maps, acquired, where="in the SSDU validation batch")
        if maps is not None
        else None
    )
    metrics.update(
        zero_filled_metrics(
            strategy.validation_metrics_computer,
            context,
            target_batch,
            operator,
            strategy._ZF_BASELINE_METRICS,
            transform=scoring_transform(strategy.config),
            batch_data=batch_data,
        )
    )
    metrics.update(
        zero_filled_context_metrics(
            strategy.validation_metrics_computer, context, target_batch, operator, batch_data
        )
    )
    return metrics


def ssdu_validation_forward(
    strategy: Any, input_batch: torch.Tensor, batch_context: dict[str, Any], **kwargs: Any
) -> torch.Tensor:
    r"""``f(A^H y)`` with DC on the acquired lines, Noisier2Noise-corrected on
    :math:`\Omega` under Robust SSDU (Eq. 36) and brought back to an image."""
    y, acquired, maps = strategy._measurement(batch_context)
    lr_image, forward_kwargs, bc = strategy._network(
        batch_context, y, acquired, maps, validation=True
    )
    lr_image = strategy._apply_input_conditioning(lr_image, bc)
    image = strategy.env.generator(lr_image, **forward_kwargs)
    if strategy.noisier2noise:
        corrected = noisier2noise_correct(kspace_of(image, maps), y, acquired, strategy.alpha)
        image = image_of(corrected, maps, None)
    # F S x_hat is blind where S = 0, so the network's image there is unidentified.
    return image if maps is None else image * coil_support(maps).to(image.real.dtype)


def ssdu_validation_loss(
    strategy: Any, target_batch: torch.Tensor, batch_context: dict[str, Any], batch_data: Any
) -> torch.Tensor:
    """The SSDU objective on the validation measurement, a held-out split of Omega.

    Each sample's split and, under Robust SSDU, its injected noise are seeded by its own
    ``(file_id, slice_index)`` on separate streams, so they are the same every pass and at any
    batch size; the scored forward is the split one, not the metrics' one.
    """
    if batch_context.get("measured_kspace") is None or batch_context.get("mask") is None:
        raise ValueError(
            f"{type(strategy).__name__}: the validation batch carries no measured_kspace/mask, "
            "so the SSDU objective cannot be evaluated."
        )
    seed = strategy._split_seed
    rows = int(strategy._measurement(batch_context)[1].shape[0])
    split_generators = validation_sample_generators("ssdu", batch_data, rows, seed)
    noise_generators = (
        validation_sample_generators("ssdu_noise", batch_data, rows, seed)
        if strategy.noisier2noise
        else None
    )
    return ssdu_objective(
        strategy,
        batch_context,
        target_batch,
        batch_data,
        split_generators=split_generators,
        noise_generators=noise_generators,
    )
