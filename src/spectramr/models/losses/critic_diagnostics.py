"""Which critic diagnostics an adversarial loss defines, and how they are computed.

Critic accuracy needs a decision threshold on the critic's output. A loss family has
one only when its discriminator loss is NOT invariant under ``D -> D + c``; when it is,
every threshold is arbitrary and no accuracy is emitted. The table, per family:

============  =========================================  =========
family        discriminator loss                         threshold
============  =========================================  =========
gan_standard  BCE-with-logits, targets 1 / 0             0.0
gan_lsgan     squared error to targets 1 / 0             0.5
gan_hinge     relu(1 - D(real)) + relu(1 + D(fake))      0.0
gan_wgan      -E[D(real)] + E[D(fake)] (shift-invariant) none
gan_ralsgan   depends only on D(x) - E[D(y)] (invariant) none
============  =========================================  =========

Label smoothing moves the LSGAN targets to ``1 - s`` and ``s``, whose midpoint stays
0.5, and the hinge's real margin only; neither moves the threshold. ``wgan-gp`` builds
``gan_wgan``. The gradient-penalty norm is defined wherever the WGAN-GP penalty is on
(``lambda_gp > 0``); R1 is a different quantity (reals, target 0) and is not reported.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.metrics.diagnostic_columns import D_ACC_COLUMN, GP_NORM_COLUMN
from spectramr.models.losses.gan_loss_library import (
    AdversarialLossStrategy,
    HingeLoss,
    LSGANLoss,
    RALSGANLoss,
    StandardGANLoss,
    WGANLoss,
)

CRITIC_DECISION_THRESHOLDS: Mapping[type[AdversarialLossStrategy], float | None] = {
    StandardGANLoss: 0.0,
    LSGANLoss: 0.5,
    HingeLoss: 0.0,
    WGANLoss: None,
    RALSGANLoss: None,
}


def adversarial_family(adversarial: Any) -> AdversarialLossStrategy | None:
    """The real/fake strategy inside a library adversarial module, or ``None`` if there is none."""
    inner = getattr(adversarial, "adv_strategy", adversarial)
    return inner if isinstance(inner, AdversarialLossStrategy) else None


def critic_decision_threshold(adversarial: Any) -> float | None:
    """Threshold above which the critic says "real", or ``None`` where accuracy is undefined.

    Raises:
        TypeError: for a library strategy with no row in the table, so a new family
            has to decide rather than silently report nothing.
    """
    family = adversarial_family(adversarial)
    if family is None:
        return None
    try:
        return CRITIC_DECISION_THRESHOLDS[type(family)]
    except KeyError:
        raise TypeError(
            f"{type(family).__name__} has no entry in CRITIC_DECISION_THRESHOLDS; declare "
            "its threshold, or None when its discriminator loss is shift-invariant."
        ) from None


def penalty_is_active(adversarial: Any) -> bool:
    """Whether the library module applies the WGAN-GP penalty on its discriminator step."""
    if adversarial_family(adversarial) is None:
        return False
    return float(getattr(adversarial, "lambda_gp", 0.0) or 0.0) > 0.0


def critic_diagnostic_columns(adversarial: Any) -> tuple[str, ...]:
    """The CSV columns the critic step of an arm with this adversarial module can fill."""
    columns: list[str] = []
    if critic_decision_threshold(adversarial) is not None:
        columns.append(D_ACC_COLUMN)
    if penalty_is_active(adversarial):
        columns.append(GP_NORM_COLUMN)
    return tuple(columns)


def _flat_scores(scores: Any) -> torch.Tensor | None:
    """All critic outputs flattened; a multi-scale critic returns one tensor per scale."""
    if torch.is_tensor(scores):
        parts = [scores]
    elif isinstance(scores, (list, tuple)) and scores and all(torch.is_tensor(t) for t in scores):
        parts = list(scores)
    else:
        return None
    if any(t.is_complex() for t in parts):
        return None
    return torch.cat([t.detach().reshape(-1) for t in parts])


def critic_accuracy(real_scores: Any, fake_scores: Any, threshold: float) -> torch.Tensor | None:
    """Mean of the real-side and fake-side accuracy over every critic output (each patch).

    "Says real" is ``score > threshold``, so a constant critic scores exactly 0.5.
    A 0-d tensor on the scores' device; ``None`` when the outputs are not real tensors.
    """
    real, fake = _flat_scores(real_scores), _flat_scores(fake_scores)
    if real is None or fake is None:
        return None
    real_acc = (real > threshold).float().mean()
    fake_acc = (fake <= threshold).float().mean()
    return 0.5 * (real_acc + fake_acc)


__all__ = [
    "CRITIC_DECISION_THRESHOLDS",
    "adversarial_family",
    "critic_accuracy",
    "critic_decision_threshold",
    "critic_diagnostic_columns",
    "penalty_is_active",
]
