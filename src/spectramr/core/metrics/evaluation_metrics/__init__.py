"""Core evaluation metrics implementation.

This module serves as the Single Source of Truth (SSOT) for evaluation metrics
used across the codebase, including PSNR, SSIM, FID, and others.

This module deliberately writes NO environment variables. It used to run, at
import time::

    os.environ.setdefault("TMPDIR", "/tmp/<username>")
    if torch.cuda.is_available():
        os.environ["TORCH_CUDA_EAGER_CACHE_MANAGER"] = "1"

All three parts of that were wrong (#1250):

* the path hardcoded one developer's username, and ``/tmp`` is sticky, so on a
  shared cluster node the directory belongs to whoever created it first;
* ``TMPDIR`` is tier 2 of ``env_resolver.resolve_cache_root``, so a metrics
  import silently redirected the framework-wide cache root -- and whether it
  won depended on import order, which no caller controls;
* the assignment sat BELOW this module's own ``import torch``, where PyTorch
  has already read those variables, so it was inert even on its own terms.

``main.py`` owns this bootstrap: it calls ``configure_cache_environment()`` and
sets ``TORCH_CUDA_EAGER_CACHE_MANAGER`` unconditionally ABOVE ``import torch``,
and every entry point reaches it (``cli/app.py`` imports ``spectramr.main``).
Declare ``TMPDIR`` or ``SPECTRAMR_CACHE_ROOT`` in ``.env`` to steer the cache
root; do not re-add a writer here.
"""

from spectramr.core.metrics.evaluation_metrics.artefact import GhostingRatio, ZipperDetection
from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.evaluation_metrics.complex_fidelity import (
    IPEN,
    ComplexHFEN,
    PhaseMSE,
    apply_log_filter,
)
from spectramr.core.metrics.evaluation_metrics.fid import FID
from spectramr.core.metrics.evaluation_metrics.image_data_range import resolve_image_data_range
from spectramr.core.metrics.evaluation_metrics.inception_score import InceptionScoreMetric
from spectramr.core.metrics.evaluation_metrics.kid import KID
from spectramr.core.metrics.evaluation_metrics.kspace_spectral import (
    KSpaceError,
    KSpaceErrorCombined,
    KSpaceErrorPerCoil,
    PowerSpectrumConsistency,
    SpikeDetection,
)
from spectramr.core.metrics.evaluation_metrics.lpips import LPIPS
from spectramr.core.metrics.evaluation_metrics.med_fid import MedFID
from spectramr.core.metrics.evaluation_metrics.no_reference import (
    CJV,
    CNR,
    EFC,
    FBER,
    NRIQA,
    GradientEntropy,
    NormalizedGradientSquared,
)
from spectramr.core.metrics.evaluation_metrics.overlap_scores import Dice, IoU
from spectramr.core.metrics.evaluation_metrics.pointwise import (
    MAE,
    MSE,
    NMSE,
    NRMSE,
    RMSE,
    SNR,
    CosineSimilarity,
    GradientError,
    PearsonCorrelation,
)
from spectramr.core.metrics.evaluation_metrics.psnr import PSNR
from spectramr.core.metrics.evaluation_metrics.robust_psnr import RobustMRI_PSNR
from spectramr.core.metrics.evaluation_metrics.ssim import ClinicalSSIM, SSIMMetric
from spectramr.core.metrics.evaluation_metrics.ssim_core import compute_ssim_map, gaussian_kernel
from spectramr.core.metrics.evaluation_metrics.ssim_torchmetrics import MSSSIM, UQI
from spectramr.core.metrics.evaluation_metrics.structural import FSIM, GMSD, VIF
from spectramr.core.metrics.evaluation_metrics.torchmetrics_gate import torchmetrics_available

__all__ = [
    "CJV",
    "CNR",
    "EFC",
    "FBER",
    "FID",
    "FSIM",
    "GMSD",
    "IPEN",
    "IS",
    "KID",
    "LPIPS",
    "MAE",
    "MSE",
    "MSSSIM",
    "NMSE",
    "NRIQA",
    "NRMSE",
    "PSC",
    "PSNR",
    "RMSE",
    "SNR",
    "SSIM",
    "UQI",
    "VIF",
    "BaseMetric",
    "ClinicalSSIM",
    "ComplexHFEN",
    "CosineSimilarity",
    "Dice",
    "GhostingRatio",
    "GradientEntropy",
    "GradientError",
    "InceptionScoreMetric",
    "IoU",
    "KSpaceError",
    "KSpaceErrorCombined",
    "KSpaceErrorPerCoil",
    "MedFID",
    "NormalizedGradientSquared",
    "PearsonCorrelation",
    "PhaseMSE",
    "PowerSpectrumConsistency",
    "RobustMRI_PSNR",
    "SSIMMetric",
    "SpikeDetection",
    "ZipperDetection",
    "apply_log_filter",
    "compute_ssim_map",
    "gaussian_kernel",
    "resolve_image_data_range",
    "torchmetrics_available",
]

SSIM = SSIMMetric
IS = InceptionScoreMetric
PSC = PowerSpectrumConsistency
