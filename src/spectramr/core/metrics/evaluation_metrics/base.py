"""The metric base class, the shared logger and the image-chunk helper."""

import logging
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn as nn

from spectramr.core.types import Image, Tensor

logger = logging.getLogger("spectramr.core.metrics.evaluation_metrics")
#: Images per network forward in the feature/perceptual metrics: a folded validation
#: volume is hundreds of slices, and one pass over all of them holds tens of GiB.
METRIC_CHUNK_IMAGES = 16


def _image_chunks(*tensors: Tensor) -> Iterator[tuple[Tensor, ...]]:
    """Yield aligned slices of at most ``METRIC_CHUNK_IMAGES`` images from each tensor."""
    size = METRIC_CHUNK_IMAGES
    for lo in range(0, tensors[0].shape[0], size):
        yield tuple(t[lo : lo + size] for t in tensors)


class BaseMetric(nn.Module):  # type: ignore[misc]
    """Base class for all metrics.

    Class attributes
    ----------------
    INPUT_SIGNATURE : str
        Declares the expected input contract so the dynamic metric loop
        in :class:`EvaluationMetrics` can skip metrics whose input
        contract does not match a standard ``(pred, target)`` image
        pair. Valid values:

        * ``"image_pair"`` (default) — both inputs are 4-D image tensors
          ``(B, C, H, W)``.
        * ``"landmark_pair"`` — both inputs are arrays of landmark
          coordinates ``(K, ndim)``; e.g. TRE.
        * ``"displacement_field"`` — ``preds`` is a dense displacement
          field ``(B, ndim, *spatial)``; ``target`` is ignored or also a
          field; e.g. folding-fraction, DVF-MAE.
        * ``"volume_3d"`` — ``preds`` is at least 3-D spatial; e.g.
          through-plane FWHM.
        * ``"distribution"`` — requires accumulation across many samples;
          e.g. FID, KID, FRD, MedFID, MMD, sliced-Wasserstein.
        * ``"sequence_temporal"`` — requires a time/repetition axis;
          e.g. ICC(3,1), Bland-Altman LoA across replicates.
        * ``"perfusion_curves"``, ``"diffusion_dwi"``, ``"flow_3d"``,
          ``"spectrum"`` — domain-specific signatures.

        The dynamic metric loop in :class:`EvaluationMetrics` only calls
        metrics with ``INPUT_SIGNATURE == "image_pair"`` to avoid
        propagating spurious NaN values into report tables (regression
        of the 2026-05-05 NaN-tables bug).

    REQUIRES_MATCHING_SHAPES : bool
        When ``True`` (default) :meth:`forward` raises on a pred/target
        shape mismatch instead of letting the subclass broadcast. Set it
        ``False`` only on a metric that *deliberately* consumes a wider
        prediction than its target — e.g. a distribution head scored by
        ``gaussian_nll``, which slices ``[mean, logvar]`` itself.
    ALLOWS_UNEQUAL_SAMPLE_COUNT : bool
        Set ``True`` on a distribution-vs-distribution metric to free the
        leading sample axis while keeping every trailing dim checked. This
        is the correct opt-out for unequal cardinality; clearing
        ``REQUIRES_MATCHING_SHAPES`` for that purpose disables the guard
        completely and was how a ``[mean, logvar]`` head silently scored
        against a 1-channel target.
    """

    INPUT_SIGNATURE: str = "image_pair"

    #: Guard against the silent-broadcast class (pitfall #18). ``PSNR`` and ``SSIM``
    #: assert on shape and surface as NaN, but ``NRMSE``/``NMSE``/``MAE``/``MSE``
    #: reduce with plain broadcasting: a ``[B, 2, H, W]`` prediction against a
    #: ``[B, 1, H, W]`` target folds the second channel into the error and returns a
    #: finite, plausible, meaningless number. A NaN gets noticed; a wrong number gets
    #: published. This makes the mismatch fail loudly for every image-pair metric.
    REQUIRES_MATCHING_SHAPES: bool = True

    #: Narrow relaxation for distribution-vs-distribution metrics (Wasserstein, MMD,
    #: sliced-Wasserstein): they compare two point sets whose cardinality legitimately
    #: differs (N degraded vs M clean), so the leading sample axis is free while every
    #: trailing dim still has to match. Use this instead of clearing
    #: ``REQUIRES_MATCHING_SHAPES``, which switches off shape checking *entirely* and
    #: lets a ``[B, 2, H, W]`` head ravel against a ``[B, 1, H, W]`` target.
    ALLOWS_UNEQUAL_SAMPLE_COUNT: bool = False

    def __init__(self, device: str | torch.device = "cpu"):
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.summarize = False  # Default: compute per batch

    def to(self, *args: Any, **kwargs: Any) -> Any:
        """Move the module *and* keep the ``self.device`` label truthful.

        ``self.device`` is not decoration: ``compute_metric`` implementations do
        ``preds = preds.to(self.device)``. Plain ``nn.Module.to()`` moves the
        buffers but leaves the label, so a metric placed on CUDA after
        construction drags its CUDA inputs back to the CPU and computes there --
        the right answer on the wrong device, silently.
        """
        module = super().to(*args, **kwargs)
        device, *_ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            module.device = device
        return module

    def update(self, preds: torch.Tensor, target: torch.Tensor, **kwargs: Any) -> None:
        """Update metric state.

        Subclasses should override this for summary metrics (is_summary=True).
        """
        pass

    def compute(self) -> Any:
        """Compute metric."""
        pass

    def forward(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        """Default forward pass validation.

        Raises:
            ValueError: when ``REQUIRES_MATCHING_SHAPES`` and pred/target shapes
                disagree — a broadcast here yields a finite, wrong score.
        """
        self._check_shapes(preds, target)
        return self.compute_metric(preds, target, **kwargs)

    def _check_shapes(self, preds: Image, target: Image) -> None:
        """Fail loudly on a pred/target shape mismatch (no silent broadcast)."""
        if not self.REQUIRES_MATCHING_SHAPES:
            return
        if not (isinstance(preds, torch.Tensor) and isinstance(target, torch.Tensor)):
            return
        if preds.shape == target.shape:
            return
        if self.ALLOWS_UNEQUAL_SAMPLE_COUNT:
            # Only the sample axis may differ. Every trailing dim still has to
            # agree, so a [B, 2, H, W] head against a [B, 1, H, W] target stays
            # an error here instead of being ravelled into a plausible number.
            if (
                preds.ndim == target.ndim
                and preds.ndim >= 1
                and preds.shape[1:] == target.shape[1:]
            ):
                return
            raise ValueError(
                f"{type(self).__name__}: prediction shape {tuple(preds.shape)} != "
                f"target shape {tuple(target.shape)}. This metric compares two point "
                "sets, so the leading sample axis may differ — but every trailing "
                f"dim must match, and {tuple(preds.shape[1:])} != "
                f"{tuple(target.shape[1:])}. Flattening these would return a finite "
                "but meaningless distance."
            )
        raise ValueError(
            f"{type(self).__name__}: prediction shape {tuple(preds.shape)} != target "
            f"shape {tuple(target.shape)}. Broadcasting these would return a finite "
            "but meaningless score (e.g. a 2-channel [mean, logvar] head reduced "
            "against a 1-channel target). Slice the prediction to the channel the "
            "metric grades, or set REQUIRES_MATCHING_SHAPES = False on a metric that "
            "deliberately consumes a distribution head."
        )

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        """Compute metric for a batch."""
        raise NotImplementedError

    def _to_tensor(self, x: Any) -> Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(self.device)
        return torch.tensor(x, device=self.device)
