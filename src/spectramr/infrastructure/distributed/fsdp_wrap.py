"""FSDP2 (``fully_shard``) wrap helper.

Reads ``parallel.fsdp`` and shards a model in place with
``torch.distributed.fsdp.fully_shard`` on a ``DeviceMesh``. FSDP2 adds no wrapper
class: the model keeps its type (it gains ``FSDPModule``), its parameters become
DTensors, and ``torch.nn.utils.clip_grad_norm_`` over them is already the global
norm. The names of the sharded units are recorded on the root so the EMA shadow can
be sharded identically (:func:`shard_like`).
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from spectramr.infrastructure.distributed.fsdp_scalars import lift_scalars
from spectramr.infrastructure.distributed.fsdp_wrap_plan import (
    _check_tensor_parallel_compatible,
    _resolve_mixed_precision_policy,
    _select_units,
)

logger = logging.getLogger(__name__)

#: Attribute on the root holding the dotted names of its ``fully_shard`` units ("" = root).
FSDP_UNITS_ATTR = "_spectramr_fsdp_units"


def resolve_fsdp_precision(fsdp_cfg: Any, precision_cfg: Any = None) -> str | None:
    """The precision FSDP runs in: ``"fp16"``, ``"bf16"`` or ``None`` (single precision).

    ``optimization.precision`` owns the arm's precision, the same block DeepSpeed reads, so
    FSDP follows it: off means float32, and ``enabled`` with no dtype means float16, the
    global convention. ``parallel.fsdp.mixed_precision`` overrides it when an arm names one.
    """
    from spectramr.infrastructure.training.mixed_precision import resolve_amp_precision

    explicit = getattr(fsdp_cfg, "mixed_precision", None)
    if explicit is not None:
        return explicit
    enabled, resolved = resolve_amp_precision(
        bool(getattr(precision_cfg, "enabled", False)),
        getattr(precision_cfg, "dtype", None),
    )
    if not enabled:
        return None
    return resolved


def fsdp_shard_mesh(mesh: Any, sharding_strategy: str) -> Any:
    """The slice of the run's one DeviceMesh that FSDP shards over.

    ``full_shard`` and ``shard_grad_op`` shard over ``dp_shard`` alone (1-D).
    ``no_shard`` and ``hybrid_shard`` use the 2-D (replicate, shard) pair. The mesh is
    built once by ``infrastructure.distributed.mesh``, so FSDP never creates groups of its own.

    With context or spatial peers (``cp`` or ``sp > 1``) the shard axis also spans them:
    the peers hold identical parameters and each computes a partial gradient, so the
    reduce-scatter must average over ``dp x cp x sp``, as DDP's ``grad_group`` does.
    """
    from spectramr.infrastructure.distributed.mesh import (
        DATA_PARALLEL_DIMS,
        GRAD_REDUCE_DIM,
        GRAD_SHARD_DIM,
    )

    if sharding_strategy not in ("full_shard", "shard_grad_op", "no_shard", "hybrid_shard"):
        raise ValueError(
            f"Unknown FSDP sharding_strategy={sharding_strategy!r}. Use full_shard | "
            "shard_grad_op | no_shard | hybrid_shard."
        )
    peers = mesh["cp"].size() * mesh["sp"].size() > 1
    if sharding_strategy in ("full_shard", "shard_grad_op"):
        # dp_replicate is 1 under these strategies, so dp x cp x sp is dp_shard x cp x sp.
        return mesh[GRAD_REDUCE_DIM] if peers else mesh["dp_shard"]
    if sharding_strategy == "hybrid_shard" and peers:
        return mesh[("dp_replicate", GRAD_SHARD_DIM)]
    if peers:
        raise ValueError(
            "fsdp.sharding_strategy='no_shard' cannot average gradients over context or "
            "spatial peers (parallel.mesh.context/spatial > 1); use strategy: ddp for a "
            "replicated run."
        )
    return mesh[DATA_PARALLEL_DIMS]


def _apply_units(model: nn.Module, units: list[str], **shard_kwargs: Any) -> None:
    from torch.distributed.fsdp import fully_shard

    lifted = lift_scalars(model)
    if lifted:
        logger.info("FSDP2: %d scalar parameter(s) sharded with shape [1]", len(lifted))
    modules = dict(model.named_modules())
    for name in units:
        fully_shard(modules[name], **shard_kwargs)
    fully_shard(model, **shard_kwargs)
    setattr(model, FSDP_UNITS_ATTR, (*units, ""))


def maybe_wrap_with_fsdp(
    model: nn.Module,
    parallel_cfg: Any,
    precision_cfg: Any = None,
    device: Any = None,
    *,
    mesh: Any = None,
) -> nn.Module:
    """Shard ``model`` in place with ``fully_shard`` if ``parallel.fsdp.enabled``.

    Args:
        model: The bare ``nn.Module`` returned by the model factory, on its device.
        parallel_cfg: ``TrainingSettings.parallel`` (a ParallelismConfigSchema).
        precision_cfg: ``TrainingSettings.optimization.precision``; the source of FSDP's
            precision unless ``parallel.fsdp.mixed_precision`` names one.
        device: The run's device. Defaults to the model's parameter device.
        mesh: The run's DeviceMesh (``infrastructure.distributed.mesh.build_parallel_mesh``).
            Required when FSDP is enabled; FSDP shards over a slice of it.

    Returns:
        The same module object, now an ``FSDPModule``, or the input unchanged when FSDP
        is disabled.
    """
    cfg = getattr(parallel_cfg, "fsdp", None)
    if cfg is None or not cfg.enabled:
        return model

    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        raise RuntimeError(
            "FSDP requested but torch.distributed is not initialised. Launch with:\n"
            "    torchrun --nproc_per_node=N -m spectramr.cli train-distributed "
            "--config <arm>.yaml\n"
            "Refusing to fall back to the unsharded model: the run would complete, "
            "report success, and not have been sharded."
        )

    from torch.distributed.fsdp import CPUOffloadPolicy

    if device is None:
        device = next(model.parameters()).device
    if mesh is None:
        raise RuntimeError(
            "maybe_wrap_with_fsdp needs the run's DeviceMesh (mesh=...). FSDP shards over "
            "a slice of that one mesh; a private mesh per call would split the run's groups."
        )
    shard_mesh = fsdp_shard_mesh(mesh, cfg.sharding_strategy)
    precision = resolve_fsdp_precision(cfg, precision_cfg)
    if precision is not None and any(p.is_complex() for p in model.parameters()):
        # Neither float16 nor bfloat16 has a complex counterpart the policy could cast to.
        # Refused before any collective, so every rank raises alike.
        raise ValueError(
            f"FSDP {precision} cannot hold the complex parameters of {type(model).__name__}. "
            "Run it in float32 (optimization.precision.enabled: false)."
        )
    kwargs: dict[str, Any] = {
        "mesh": shard_mesh,
        "reshard_after_forward": cfg.sharding_strategy != "shard_grad_op",
    }
    mp_policy = _resolve_mixed_precision_policy(precision, cfg.reduce_dtype)
    if mp_policy is not None:
        kwargs["mp_policy"] = mp_policy
    if cfg.cpu_offload:
        kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=True)

    units = _select_units(model, cfg)
    _check_tensor_parallel_compatible(model, units, shard_mesh)
    _apply_units(model, units, **kwargs)
    logger.info(
        "FSDP2 sharded %s: sharding=%s mesh=%s units=%d mp=%s cpu_offload=%s",
        type(model).__name__,
        cfg.sharding_strategy,
        tuple(shard_mesh.shape),
        len(units) + 1,
        precision,
        cfg.cpu_offload,
    )
    return model


def shard_like(target: nn.Module, reference: nn.Module) -> nn.Module:
    """Shard ``target`` (a structural copy of ``reference``) onto the same units and mesh.

    For the EMA shadow: with both sharded alike, the per-step blend and the validation
    swap run shard against shard, with no gather. The shadow never runs a forward, so
    it takes no mixed-precision or offload policy.
    """
    units = getattr(reference, FSDP_UNITS_ATTR, None)
    if units is None:
        raise RuntimeError(
            f"{type(reference).__name__} was not sharded by maybe_wrap_with_fsdp, so there "
            "is no shard plan to copy onto the EMA shadow."
        )
    from spectramr.infrastructure.distributed.spatial.wrapper import SpatialModel

    if isinstance(reference, SpatialModel) and not isinstance(target, SpatialModel):
        # The shadow is a copy of the bare model built before the depth-split wrap, so the
        # wrapper's "module" unit is the shadow's root, and its children lose the prefix.
        units = tuple(name.removeprefix("module").removeprefix(".") for name in units)
    mesh = next(reference.parameters()).device_mesh
    _apply_units(target, list(dict.fromkeys(name for name in units if name)), mesh=mesh)
    return target


__all__ = ["FSDP_UNITS_ATTR", "fsdp_shard_mesh", "maybe_wrap_with_fsdp", "shard_like"]
