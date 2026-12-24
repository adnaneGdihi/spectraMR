import logging
import os
from typing import TYPE_CHECKING, Any

import torch

from spectramr.core.compute_device import resolve_torch_device
from spectramr.core.io_device import keep_compiled_kernels
from spectramr.core.seed_libraries import seed_libraries
from spectramr.core.seeding import Determinism, SeedPlan
from spectramr.infrastructure.config.env_resolver import (
    configure_cache_environment,
    resolve_cache_root,
)

if TYPE_CHECKING:
    from spectramr.config.settings import TrainingSettings

logger = logging.getLogger(__name__)


def seed_everything(
    seed: int,
    *,
    rank: int = 0,
    deterministic: bool | Determinism = Determinism.WARN,
    allow_tf32: bool = False,
    float32_matmul_precision: str = "highest",
    precision_source: str = "default",
) -> int:
    """Seed torch / numpy / random (+ CUDA) and apply the determinism policy.

    Single Source of Truth for process-level seeding from a bare seed number.
    :func:`initialize_accelerator` takes a ``SeedPlan`` and calls
    ``core.seed_libraries.seed_libraries`` directly, the same owner this wraps.

    Args:
        seed: Base seed.
        rank: DDP rank. The effective seed is ``seed + rank`` so each rank draws
            different data augmentations, while weight init (seeded before the
            rank split, or with the same seed across ranks) stays shared.
        deterministic: ``off`` / ``warn`` / ``strict`` (``training.deterministic``;
            legacy True -> warn, False -> off). ``warn``: cuDNN deterministic, no
            autotuner, ``use_deterministic_algorithms(warn_only=True)``. ``strict``
            raises on a non-deterministic op and needs ``CUBLAS_WORKSPACE_CONFIG``.
            ``off`` enables the autotuner (``benchmark=True``).
        allow_tf32: TensorFloat-32 for cuDNN convolutions and fp32 matmuls
            (``optimization.precision.allow_tf32``). Defaults to False so a
            caller that forgets the config runs true fp32, which is what V100 and
            P100 run anyway; TF32 on Ada only is what made seeds incomparable
            across GPU families. TF32 is a separate axis from ``deterministic``:
            it is reproducible, merely lower-precision.
        float32_matmul_precision: ``optimization.precision.float32_matmul_precision``;
            must agree with ``allow_tf32`` (the schema refuses a contradiction).
        precision_source: Where the two precision values came from, for the log.

        The policy is written and read back by
        :func:`spectramr.core.fp32_precision.apply_fp32_precision`, which raises
        when torch does not hold what was declared. ``SafeComplexAutocast`` is a
        scoped override of it, not a competing owner.

    Returns:
        The effective (rank-offset) seed that was applied.
    """
    plan = SeedPlan(master=seed, data_rank=rank, determinism=Determinism.coerce(deterministic))
    return seed_libraries(
        plan,
        allow_tf32=allow_tf32,
        float32_matmul_precision=float32_matmul_precision,
        precision_source=precision_source,
    )


def resolved_enable_cudnn(settings: "TrainingSettings") -> bool:
    """Resolve ``training.enable_cudnn``; an absent ``training`` block keeps cuDNN on."""
    training = settings.training
    return True if training is None else training.enable_cudnn


def apply_enable_cudnn(enabled: bool) -> None:
    """The only writer of ``torch.backends.cudnn.enabled``; warns when it turns cuDNN off."""
    if not enabled and torch.backends.cudnn.enabled:
        logger.warning(
            "[Accelerator] cuDNN disabled by configuration (training.enable_cudnn=False): "
            "convolutions and RNNs use PyTorch's native CUDA kernels."
        )
    torch.backends.cudnn.enabled = enabled


def resolved_fp32_precision(settings: "TrainingSettings") -> dict[str, Any]:
    """``optimization.precision``'s fp32 policy as keyword arguments for the seeders."""
    precision = settings.optimization.precision
    return {
        "allow_tf32": precision.allow_tf32,
        "float32_matmul_precision": precision.float32_matmul_precision,
        "precision_source": "optimization.precision",
    }


def initialize_accelerator(
    device_str: str | None,
    plan: SeedPlan,
    *,
    pipeline: str = "train",
    enable_cudnn: bool = True,
    allow_tf32: bool = False,
    float32_matmul_precision: str = "highest",
    precision_source: str = "default",
) -> torch.device:
    """
    Initialize the accelerator (GPU/CPU), set seeds, and configure precision.

    Device resolution is delegated to the SSOT policy in
    :mod:`spectramr.core.compute_device`: a heavy pipeline that cannot get an
    accelerator RAISES ``AcceleratorRequiredError`` rather than degrading to
    CPU. The old "CUDA not available. Falling back to CPU." branch is gone — it
    turned a broken GPU allocation into a silent ~100x-slower run that still
    reported success.

    Args:
        device_str: Device string ('cuda', 'cpu', 'cuda:0', 'auto', or None→auto)
        plan: The run's ``SeedPlan`` (``SeedPlan.from_settings(settings, rank)``).
            Its ``master`` seeds the run, ``data_rank`` offsets it per DDP rank,
            and its ``determinism`` sets the cuDNN policy: ``warn`` by default,
            ``off`` enables the autotuner (``benchmark=True``) for speed at the
            cost of run-to-run reproducibility.
        pipeline: Caller name; the accelerated-run contract applies when it is
            in ``HEAVY_PIPELINES``.
        enable_cudnn: ``training.enable_cudnn``. False sets
            ``torch.backends.cudnn.enabled = False`` (and keeps the autotuner
            off), routing convolutions and RNNs to PyTorch's native CUDA
            kernels; a WARNING is logged.
        allow_tf32, float32_matmul_precision, precision_source: the fp32
            policy from :func:`resolved_fp32_precision`, applied with the seeds.

    Returns:
        torch.device object

    Note:
        For DDP training, each rank gets a seed offset (``plan.data_rank``) to
        ensure different data augmentations across GPUs. Model weights should be
        initialized BEFORE calling this with rank > 0, or use the same seed
        across ranks for weight init.
    """
    # Env-var fallbacks for callers that didn't pre-set them at module
    # import time (the canonical pre-set lives in src/main.py before
    # ``import torch``, which is too late by the time we get here).
    # Keep the alloc-config string in lock-step with main.py's — see
    # ``TODO/audit/15_entry_points_bootstrap_cli.md`` F13.
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "garbage_collection_threshold:0.9",
    )

    # Configure the library caches for cluster/local environments through the
    # shared SSOT, so this entry point gets the SAME set main.py gets.
    #
    # This call site used to set three of the six by hand — TMPDIR, TORCH_HOME,
    # CUDA_CACHE_CONFIG — and it is the ONLY one that runs on the documented
    # multi-GPU path (`torchrun -m spectramr.cli train-distributed` never imports
    # main.py). The three it omitted included both caches DeepSpeed writes during
    # its own import: TRITON_CACHE_DIR (Triton ignores XDG_CACHE_HOME and defaults
    # to ~/.triton) and XDG_CACHE_HOME itself (torch's JIT extension build root
    # follows it, else ~/.cache/torch_extensions). So the cluster fix that added
    # TRITON_CACHE_DIR to main.py never applied to a distributed run, and
    # `import deepspeed` kept writing into a cluster $HOME — an opaque
    # PermissionError/OSError out of a third-party import, before any config is
    # read or any device is selected.
    cache_root = resolve_cache_root()
    configure_cache_environment(cache_root)

    # apply_enable_cudnn runs first: seed_libraries reads it to decide cudnn.benchmark.
    apply_enable_cudnn(enable_cudnn)
    worker_seed = seed_libraries(
        plan,
        allow_tf32=allow_tf32,
        float32_matmul_precision=float32_matmul_precision,
        precision_source=precision_source,
    )

    # Device resolution + the accelerated-run contract live in ONE place.
    # Raises AcceleratorRequiredError instead of degrading to CPU.
    decision = resolve_torch_device(device_str, pipeline=pipeline, source="cli/config")
    keep_compiled_kernels(decision.device, cache_root)

    logger.info(
        "[DEVICE] %s -> %s (accelerated=%s, source=%s) | Rank: %s, Seed: %s, Deterministic: %s",
        pipeline,
        decision.device,
        decision.accelerated,
        decision.source,
        plan.data_rank,
        worker_seed,
        plan.determinism.value,
    )
    if not decision.accelerated and torch.cuda.is_available():
        logger.warning(
            "[DEVICE] CUDA is available but this %s run was pinned to CPU by "
            "explicit request — the GPU will sit idle.",
            pipeline,
        )

    return torch.device(decision.device)
