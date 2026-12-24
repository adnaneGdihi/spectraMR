"""SSIM building blocks: the window, the map and the codomain guard."""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from spectramr.core.fp32_precision import autocast_off
from spectramr.core.metrics.batch_memo import memo
from spectramr.core.types import Tensor

_SSIM_ROUNDING_TOL = 1e-5


#: Set by the metrics computer: guards register here and are checked after its one transfer.
_DEFERRED: ContextVar[list[tuple[Tensor, str]] | None] = ContextVar("ssim_codomain", default=None)


@contextmanager
def deferred_codomain_checks() -> Iterator[list[tuple[Tensor, str]]]:
    """Collect the codomain guards inside the block instead of syncing on each.

    Every guarded value is returned already clamped within the rounding tolerance and is
    appended with its metric name; the caller transfers them and calls :func:`check_codomain`.
    """
    pending: list[tuple[Tensor, str]] = []
    token = _DEFERRED.set(pending)
    try:
        yield pending
    finally:
        _DEFERRED.reset(token)


def check_codomain(scalar: float, *, metric_name: str) -> None:
    """The host half of :func:`_guard_ssim_codomain`, on a value already clamped on the device."""
    if not math.isfinite(scalar) or scalar < -1.0 or scalar > 1.0:
        raise ValueError(
            f"{metric_name} returned {scalar:.6g}, outside its codomain "
            "[-1, 1]. SSIM is bounded by construction, so this is an upstream "
            "defect (typically a data_range that does not match the inputs), not "
            "a low score. Refusing to report it as a measurement."
        )


def _guard_ssim_codomain(value: Tensor, *, metric_name: str) -> Tensor:
    """Raise if an SSIM lands outside its own codomain ``[-1, 1]``.

    SSIM is bounded by construction, so a value outside the interval is not a poor
    score -- it is proof that the inputs violated an assumption the formula makes
    (issue #180 recorded -653.8 and -958.3). The number must never reach a CSV as
    if it were data: a reader has no way to tell it apart from a real score, and a
    checkpoint selector will happily rank on it.

    ``resolve_image_data_range`` closes the known cause. This stays as the backstop
    that keeps the *class* of defect from returning through some other route, so it
    raises rather than reporting not-applicable -- an out-of-codomain result means
    something upstream is wrong, which is a crash, not an N/A.
    """
    pending = _DEFERRED.get()
    if pending is not None:
        # Within the tolerance the clamp is float32 rounding; outside it the value is kept so
        # the host check raises on it, as the synchronous branch below does.
        value = torch.where(
            value.abs() <= 1.0 + _SSIM_ROUNDING_TOL, value.clamp(-1.0, 1.0), value
        )
        pending.append((value, metric_name))
        return value
    scalar = float(value)  # single sync; the caller is about to convert anyway
    if math.isfinite(scalar) and 1.0 < abs(scalar) <= 1.0 + _SSIM_ROUNDING_TOL:
        return value.clamp(-1.0, 1.0)  # float32 rounding of a mean map, not a defect
    check_codomain(scalar, metric_name=metric_name)
    return value


def gaussian_kernel(window_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Create Gaussian kernel."""
    coords = torch.arange(window_size, dtype=torch.float32, device=device)
    coords -= window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g /= g.sum()
    g_2d = g[:, None] * g[None, :]
    return g_2d.expand(1, 1, window_size, window_size).contiguous()


def _windowed(img: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    return F.conv2d(img, window, padding=window.shape[-1] // 2, groups=img.shape[1])


def _image_moments(img: torch.Tensor, window: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``(mu, mu^2, sigma^2)`` of one image under the window."""
    mu = _windowed(img, window)
    mu_sq = mu.pow(2)
    return mu, mu_sq, torch.clamp(_windowed(img * img, window) - mu_sq, min=0.0)


def _pair_moments(
    img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor, share: str | None
) -> tuple[torch.Tensor, ...]:
    """``(mu1^2, mu2^2, mu1 mu2, sigma1^2, sigma2^2, sigma12)`` under the window."""
    x, y, w = img1.float(), img2.float(), window.float()
    mu1, mu1_sq, sigma1_sq = _image_moments(x, w)
    if share is None:
        mu2, mu2_sq, sigma2_sq = _image_moments(y, w)
    else:
        # The reference is graded against the prediction and the zero-filled baseline.
        mu2, mu2_sq, sigma2_sq = memo(f"{share}:reference", lambda: _image_moments(y, w), img2)
    mu1_mu2 = mu1 * mu2
    return mu1_sq, mu2_sq, mu1_mu2, sigma1_sq, sigma2_sq, _windowed(x * y, w) - mu1_mu2


def compute_ssim_map(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window: torch.Tensor,
    data_range: float = 1.0,
    k1: float = 0.01,
    k2: float = 0.03,
    *,
    share: str | None = None,
) -> torch.Tensor:
    """Compute SSIM map.

    AMP-safe. Under an active ``fp16`` autocast the squared intermediates
    (``img1 * img1`` and the windowed sums) overflow the ``float16`` range
    (max ~6.5e4) for any input magnitude above ~256 -> ``Inf - Inf = NaN``.
    Because ``fft_ops`` already isolates its round-trips this way, we mirror it
    here: disable autocast and upcast to ``float32`` for the whole computation,
    so the result matches the (correct) full-precision path and a genuine NaN in
    the model output still propagates (we upcast the *artifact* away, never a
    real signal -- pitfall #9). ``auto_range`` conditioning alone cannot help
    because the overflow precedes the SSIM ratio.

    ``C1`` and ``C2`` are the only stabilisers: both are strictly positive for a
    positive ``data_range``, so the denominator cannot vanish and SSIM(x, x) is
    exactly 1 on a flat region, which covers most of an MRI slice's background.

    ``share`` names the window. Calls with one name on the same two images reuse the windowed
    means and variances, which do not depend on ``data_range`` (``ssim`` and ``clinical_ssim``).

    Raises:
        ValueError: A scalar ``data_range`` is not positive, which leaves 0/0 on
            every flat window.
    """
    if not isinstance(data_range, torch.Tensor) and data_range <= 0:
        raise ValueError(f"SSIM data_range must be > 0; got {data_range!r}")
    with autocast_off(img1):
        if isinstance(data_range, torch.Tensor):
            data_range = data_range.float()

        def moments() -> tuple[torch.Tensor, ...]:
            return _pair_moments(img1, img2, window, share)

        mu1_sq, mu2_sq, mu1_mu2, sigma1_sq, sigma2_sq, sigma12 = (
            moments() if share is None else memo(share, moments, img1, img2)
        )

        C1 = (k1 * data_range) ** 2  # noqa: N806
        C2 = (k2 * data_range) ** 2  # noqa: N806

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
    return ssim_map
