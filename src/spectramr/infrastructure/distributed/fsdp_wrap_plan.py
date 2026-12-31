"""FSDP2 shard planning: the mixed-precision policy and which submodules become shard units."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _resolve_mixed_precision_policy(dtype_name: str | None, reduce_dtype: str = "float32") -> Any:
    if dtype_name is None:
        return None
    from torch.distributed.fsdp import MixedPrecisionPolicy

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16}
    if dtype_name not in dtype_map:
        raise ValueError(f"Unknown FSDP mixed_precision={dtype_name!r}. Use fp16 | bf16 | null.")
    dtype = dtype_map[dtype_name]
    resolved = {"float32": torch.float32, "match_param": dtype}
    if reduce_dtype not in resolved:
        raise ValueError(f"Unknown FSDP reduce_dtype={reduce_dtype!r}. Use float32 | match_param.")
    return MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=resolved[reduce_dtype])


def _resolve_layer_classes(names: tuple[str, ...]) -> set[type]:
    """Turn configured class NAMES into the classes FSDP shards on.

    Names, not import paths, because that is what a user reading a model's
    ``print(model)`` output actually sees. An unresolvable name RAISES rather than
    being dropped, since a silently-dropped name shrinks the shard set unseen.
    """
    candidates: dict[str, type] = {}

    def _collect(module: Any) -> None:
        for attr in dir(module):
            obj = getattr(module, attr, None)
            if isinstance(obj, type) and issubclass(obj, nn.Module):
                candidates.setdefault(obj.__name__, obj)

    _collect(nn)
    for module_path in (
        "spectramr.models.blocks",
        "spectramr.models.layers",
        "spectramr.models.generators",
        # The transformer blocks the tensor-parallel plan splits; not package exports.
        "spectramr.models.generators.dit_backbone",
        "spectramr.models.generators.uvit_backbone",
    ):
        try:
            _collect(__import__(module_path, fromlist=["*"]))
        except Exception:  # pragma: no cover - optional model deps
            logger.debug("could not scan %s for FSDP layer classes", module_path)

    missing = sorted(name for name in names if name not in candidates)
    if missing:
        raise ValueError(
            f"fsdp.transformer_layer_cls names {missing} match no nn.Module subclass in "
            "torch.nn or the model packages. A name that resolves to nothing would "
            "silently shrink the shard set."
        )
    return {candidates[name] for name in names}


def _transformer_block_units(model: nn.Module, cfg: Any) -> list[str]:
    declared = tuple(getattr(cfg, "transformer_layer_cls", ()) or ())
    if not declared:
        raise ValueError(
            "fsdp.auto_wrap_policy='transformer_block' requires a non-empty "
            "fsdp.transformer_layer_cls. An empty class set matches no module, so "
            "FSDP would shard only the root while reporting per-block units."
        )
    classes = tuple(_resolve_layer_classes(declared))
    units = [name for name, module in model.named_modules() if name and isinstance(module, classes)]
    if not units:
        raise ValueError(
            f"fsdp.transformer_layer_cls {list(declared)} matched no submodule of "
            f"{type(model).__name__}."
        )
    return sorted(units, key=lambda n: n.count("."), reverse=True)


def _size_based_units(model: nn.Module, cfg: Any) -> list[str]:
    # Post-order, as FSDP1's size policy: a module whose parameters not yet
    # claimed by a deeper unit reach min_num_params becomes a unit itself.
    # A list or dict of modules has no forward for fully_shard to hook, so its parent takes it.
    named = [
        (name, module)
        for name, module in model.named_modules()
        if name and type(module).forward is not nn.Module.forward
    ]
    claimed: set[int] = set()
    units = []
    for name, module in sorted(named, key=lambda nm: nm[0].count("."), reverse=True):
        free = [p for p in module.parameters() if id(p) not in claimed]
        if sum(p.numel() for p in free) >= cfg.min_num_params:
            units.append(name)
            claimed.update(id(p) for p in free)
    return units


def _declared_block_units(model: nn.Module, _cfg: Any) -> list[str]:
    """The modules each network in ``model`` names in its ``shard_blocks``: dotted paths of its own
    submodules, where a ``ModuleList`` or ``ModuleDict`` stands for each of its entries."""
    units: dict[str, None] = {}
    for name, module in model.named_modules():
        for path in getattr(type(module), "shard_blocks", ()):
            try:
                block = module.get_submodule(path)
            except AttributeError as exc:
                raise ValueError(
                    f"{type(module).__name__}.shard_blocks names {path!r}, which it does not have."
                ) from exc
            held = isinstance(block, (nn.ModuleList, nn.ModuleDict))
            paths = [f"{path}.{key}" for key, _ in block.named_children()] if held else [path]
            for found in paths:
                if type(module.get_submodule(found)).forward is nn.Module.forward:
                    raise ValueError(
                        f"{type(module).__name__}.shard_blocks: {found!r} has no forward, which is "
                        "where FSDP gathers its weights."
                    )
                units[f"{name}.{found}".lstrip(".")] = None
    if not units:
        raise ValueError(
            f"fsdp.auto_wrap_policy='declared_blocks': no network in {type(model).__name__} "
            "declares shard_blocks. Declare them on the class, or use size_based."
        )
    return sorted(units, key=lambda n: n.count("."), reverse=True)


#: Shard units per ``fsdp.auto_wrap_policy``, deepest first.
_UNITS_BY_POLICY: dict[str, Callable[[nn.Module, Any], list[str]]] = {
    "none": lambda _model, _cfg: [],
    "transformer_block": _transformer_block_units,
    "size_based": _size_based_units,
    "declared_blocks": _declared_block_units,
}


def _select_units(model: nn.Module, cfg: Any) -> list[str]:
    """Dotted names of the submodules that become their own shard unit, deepest first."""
    policy = cfg.auto_wrap_policy
    if policy not in _UNITS_BY_POLICY:
        raise ValueError(
            f"Unknown FSDP auto_wrap_policy={policy!r}. Use size_based | "
            "transformer_block | declared_blocks | none."
        )
    return _UNITS_BY_POLICY[policy](model, cfg)


def _check_tensor_parallel_compatible(model: nn.Module, units: list[str], shard_mesh: Any) -> None:
    """Refuse a shard layout that would cross, or cut into, the tensor-parallel split.

    Tensor ranks hold different slices, so sharding or reducing across them mixes
    unrelated tensors. A unit strictly inside a split block would also reshard the
    weights that block reads directly (``proj.weight``) outside the unit's forward.
    """
    from spectramr.infrastructure.distributed.mesh import REPLICA_DIMS
    from spectramr.infrastructure.distributed.tensor_parallel.plan import TP_PLAN_ATTR

    plan = getattr(model, TP_PLAN_ATTR, None)
    if plan is None:
        return
    dims = tuple(shard_mesh.mesh_dim_names or ())
    if not dims or not set(dims) <= set(REPLICA_DIMS):
        raise RuntimeError(
            f"FSDP over a tensor-parallel model must shard over {REPLICA_DIMS} only (data "
            f"parallel, flattened with context peers); the shard mesh spans {dims}."
        )
    inside = [u for u in units if any(u.startswith(block + ".") for block in plan.blocks)]
    if inside:
        raise ValueError(
            f"FSDP units {inside[:3]} lie inside tensor-parallel blocks; shard the "
            "enclosing transformer blocks instead (auto_wrap_policy: transformer_block)."
        )
