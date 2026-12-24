"""Seed the process-global libraries from a ``SeedPlan`` and apply the determinism policy.

Host-side, once per run on each data rank, from ``initialize_accelerator``, ``seed_everything`` and the
training pipeline's seeding stage.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

from spectramr.core.cublas_workspace import CUBLAS_WORKSPACE_DETERMINISTIC
from spectramr.core.device_backend import accelerator_backends
from spectramr.core.env_names import CUBLAS_WORKSPACE_CONFIG
from spectramr.core.fp32_precision import apply_fp32_precision
from spectramr.core.seeding import Determinism, SeedPlan

logger = logging.getLogger(__name__)

_PHASES = ("init", "data")

__all__ = ["seed_libraries"]


def seed_libraries(
    plan: SeedPlan,
    phase: str | None = None,
    *,
    allow_tf32: bool = False,
    float32_matmul_precision: str = "highest",
    precision_source: str = "default",
) -> int:
    """Seed torch / numpy / random (+ CUDA) with ``master + data_rank``; apply the determinism policy.

    ``phase`` ("init" or "data") only labels the log; it defaults to "data" on a nonzero ``data_rank``.
    NumPy takes at most 32 bits, so a master past 2**32 seeds it with ``plan.numpy_seed()``.
    """
    phase = phase or ("data" if plan.data_rank else "init")
    if phase not in _PHASES:
        raise ValueError(f"seed phase {phase!r} is not one of {_PHASES}")
    worker_seed = plan.global_seed()
    torch.manual_seed(worker_seed)
    np.random.seed(plan.numpy_seed())
    random.seed(worker_seed)
    for backend in accelerator_backends():
        backend.manual_seed_all(worker_seed)
    _apply_determinism(plan.determinism)
    apply_fp32_precision(allow_tf32, float32_matmul_precision)
    cudnn = torch.backends.cudnn
    logger.info(
        "[Accelerator] seed phase=%s determinism=%s cudnn.enabled=%s cudnn.benchmark=%s "
        "allow_tf32=%s float32_matmul_precision=%s (source=%s)",
        *(phase, plan.determinism.value, cudnn.enabled, cudnn.benchmark),
        *(allow_tf32, float32_matmul_precision, precision_source),
    )
    return worker_seed


def _apply_determinism(mode: Determinism) -> None:
    if mode is Determinism.OFF:
        # The autotuner is meaningless without cuDNN, which initialize_accelerator owns.
        torch.backends.cudnn.benchmark = torch.backends.cudnn.enabled
        torch.backends.cudnn.deterministic = False
        return
    if (
        mode is Determinism.STRICT
        and os.environ.get(CUBLAS_WORKSPACE_CONFIG) != CUBLAS_WORKSPACE_DETERMINISTIC
    ):
        raise RuntimeError(
            f"determinism=strict needs {CUBLAS_WORKSPACE_CONFIG}={CUBLAS_WORKSPACE_DETERMINISTIC!r} "
            f"set before torch is imported; found {os.environ.get(CUBLAS_WORKSPACE_CONFIG)!r}."
        )
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=mode is Determinism.WARN)
