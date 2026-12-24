"""Resolution of the data range for range-sensitive image metrics."""

import torch

from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.data_range_contract import DataRangeContractError, QuantileScaleContract
from spectramr.core.metrics.outcome import MetricNotApplicableError, NotApplicableReason
from spectramr.core.types import Tensor

#: How far past a normalization contract's peak the observed data may sit before
#: the contract is declared unusable. 2.0 == 6 dB: below that, the overshoot an
#: interpolation or an augmentation leaves behind biases PSNR by a few dB; beyond
#: it, the tensor is on a different scale entirely and the reported number stops
#: being the quantity it is labelled as. See :func:`resolve_image_data_range`.
_DATA_RANGE_CONTRACT_TOLERANCE = 2.0


def _host_extent(target: Tensor) -> tuple[float, float]:
    """``(min, max)`` of ``target`` in one host transfer, shared by the metrics of a batch."""
    return memo(
        "image_target_extent",
        lambda: tuple(torch.stack([target.min(), target.max()]).float().cpu().tolist()),
        target,
    )


def resolve_image_data_range(
    target: Tensor,
    declared: float | None,
    *,
    metric_name: str,
    contract: QuantileScaleContract | None = None,
) -> float:
    """Resolve ``data_range`` for an image-domain, range-sensitive metric.

    A declared range always wins -- ``metrics.data_range`` is the config surface
    for exactly this, and a user who states the scale is not overridden by a
    guess. Next, a declared percentile scale (``contract``) sets the range to the
    level it pins, see :func:`_range_under_quantile_contract`. With neither, the
    sign of the target selects the normalization contract (``[-1, 1]`` vs
    ``[0, 1]``), which is what this code has always done and is *correct whenever
    the data honours a contract*.

    What is new is that the choice is then **verified against the tensor** instead
    of assumed. The sign test is a proxy for a contract, and on data that honours
    no contract the proxy does not fail -- it silently returns 1.0 and PSNR pegs at
    its clamp floor while SSIM leaves its own codomain (issue #180: the ``*_mno``
    cohort recorded ``train_mse = 458_341`` and SSIM values of -653.8 and -958.3,
    which is not a bad score but an impossible one).

    Deliberately NOT re-derived from ``target.max() - target.min()``. PSNR's
    ``MAX_I`` is the peak of the *representation*, not of one image, so a per-image
    extent makes the metric incomparable across images -- a dark slice spanning
    [0, 0.3] would read ~10 dB better than an identical reconstruction of a bright
    one. It would also silently restate every number the corpus has ever recorded.
    An unresolvable range is therefore reported as *not applicable*, not repaired.

    Args:
        target: Reference tensor the metric grades against.
        declared: Explicitly configured range, or ``None`` to derive one.
        metric_name: Name used in the not-applicable report.
        contract: The percentile scale the data path declares, or ``None``.

    Returns:
        The data range to use.

    Raises:
        MetricNotApplicableError: The target honours no known normalization
            contract, so no range can be derived. Declare ``metrics.data_range``
            or normalize the data.
        DataRangeContractError: ``contract`` is declared and the target
            contradicts it.
    """
    if declared is not None:
        return declared

    if contract is not None and not torch.is_complex(target):
        resolved = _range_under_quantile_contract(target, contract, metric_name=metric_name)
        if resolved is not None:
            return resolved

    lo, hi = _host_extent(target)
    sign_range = 2.0 if lo < 0.0 else 1.0

    # Both contracts peak at magnitude 1.0; only their floor differs.
    peak = max(abs(lo), abs(hi))
    if peak > _DATA_RANGE_CONTRACT_TOLERANCE:
        raise MetricNotApplicableError(
            metric_name,
            NotApplicableReason.DATA_RANGE_UNRESOLVED,
            f"target spans [{lo:.4g}, {hi:.4g}], which honours neither the [0, 1] "
            f"nor the [-1, 1] normalization contract (peak magnitude {peak:.4g} "
            f"exceeds the tolerated {_DATA_RANGE_CONTRACT_TOLERANCE:g}). A range "
            "cannot be inferred from the sign of unnormalized data. Declare "
            "`metrics.data_range` for this arm, or normalize the pipeline output.",
        )

    return sign_range


def _range_under_quantile_contract(
    target: Tensor,
    contract: QuantileScaleContract,
    *,
    metric_name: str,
) -> float | None:
    """The range a declared percentile scale establishes, verified against ``target``.

    The scale pins a quantile of the magnitude image, not its peak, so the peak
    test above is the wrong check here: it rejected every correctly scaled M4Raw
    batch whose brightest voxels reach ~2.05 (#2241). The peak is still checked,
    against the bound the declared quantile allows
    (:attr:`QuantileScaleContract.max_peak`, where the derivation is).

    A signed target is not the magnitude image the contract describes (a metric
    reading raw interleaved k-space, say), so the contract says nothing about it
    and ``None`` hands it back to the sign test, unchanged from before.
    """
    lo, hi = _host_extent(target)
    if lo < 0.0:
        return None
    if hi > contract.max_peak:
        raise DataRangeContractError(
            f"{metric_name}: the target peaks at {hi:.4g}, but the run declares "
            f"{contract.describe()}, which tolerates a peak of at most {contract.max_peak:.4g}. "
            "The normalization the configuration declares was not applied to this tensor, "
            "or was applied to a different one. Fix the data path; declaring "
            "`data.processing.data_range` would only hide it."
        )
    return contract.anchor
