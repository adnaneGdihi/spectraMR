"""DeepCompile preconditions and activation for the DeepSpeed engine."""

from __future__ import annotations

import functools
import importlib.util
import logging
from pathlib import Path
from typing import Any

from spectramr.core.compute_device import resolve_torch_device
from spectramr.core.device_backend import backend_for

logger = logging.getLogger(__name__)


def _deepcompile_device(model: Any) -> Any:
    """The device this rank compiles on: the model's, else the current CUDA device."""
    import torch

    params = getattr(model, "parameters", None)
    if callable(params):
        first = next(iter(params()), None)
        if first is not None:
            return first.device
    device = torch.device(
        resolve_torch_device(
            None, pipeline="deepcompile_runtime", source="model has no parameters"
        ).device
    )
    # The contract names a device type; this rank's own index is the backend's current one.
    return backend_for(device).device(device.index)


def _pip_nccl_include() -> str | None:
    """The header directory of the pip NCCL package torch links, or ``None`` without one."""
    try:
        spec = importlib.util.find_spec("nvidia.nccl")
    except ModuleNotFoundError:
        return None
    for root in (spec.submodule_search_locations or ()) if spec else ():
        include = Path(root) / "include"
        if (include / "nccl.h").is_file():
            return str(include)
    return None


def _build_error_summary(exc: Exception) -> str:
    """The distinct compiler ``error:`` lines of a failed build, else the message's head."""
    text = str(exc)
    errors = list(dict.fromkeys(line.strip() for line in text.splitlines() if "error:" in line))
    return f"{type(exc).__name__}: {' | '.join(errors[:3]) or text[:300]}"


@functools.cache
def deepcompile_op_build_error() -> str | None:
    """Build DeepSpeed's ``dc`` op; ``None`` when it loads, else why it does not.

    Cached because torch skips the compile on a second attempt in one process and
    reports only a missing ``dc.so``, which hides the compiler's own error.
    """
    from deepspeed.ops.op_builder.dc import DeepCompileBuilder

    class _WithPipNccl(DeepCompileBuilder):
        """Adds the pip NCCL headers, which DeepSpeed's own include list omits."""

        def include_paths(self) -> list[str]:
            nccl = _pip_nccl_include()
            return [*super().include_paths(), *([nccl] if nccl else [])]

    try:
        _WithPipNccl().load()
    except Exception as exc:
        return _build_error_summary(exc)
    return None


def _assert_deepcompile_supported(model: Any) -> None:
    """Refuse DeepCompile where it cannot run, before ``initialize``: GPU family, then op build.

    DeepCompile lowers through Inductor (DeepSpeed's CUDA accelerator default), so
    it inherits Triton's sm_70 floor; on a P100 the failure otherwise surfaces at
    the first compiled step, after the allocation has been paid for.
    """
    from spectramr.core.compile_capability import compile_backend_for, triton_available
    from spectramr.core.device_capabilities import capability_of_device

    device = _deepcompile_device(model)
    compile_backend_for(
        device.type, triton=triton_available(), capability=capability_of_device(device)
    )
    if (error := deepcompile_op_build_error()) is not None:
        raise RuntimeError(
            f"parallel.deepspeed.compile.enabled is set but DeepSpeed's `dc` op failed to "
            f"build: {error}. Fix the CUDA/torch extension build on this host, or set "
            "compile.enabled: false."
        )


def _activate_deepcompile(engine: Any, config: dict[str, Any]) -> None:
    """Call ``engine.compile()`` when the ds_config asked for DeepCompile.

    **This is the half that makes the config real.** With
    ``compile.deepcompile: true`` and no ``engine.compile()``, DeepSpeed emits
    exactly one ``log_dist_once`` line on rank 0 --

        "DeepCompile is enabled but engine.compile() has not been called;
         executing without DeepCompile until compile() runs."

    -- and runs eagerly. A once-only, rank-0, startup-time log line on a cluster
    is indistinguishable from silence, so the knob would be declared, accepted
    by DeepSpeed, faithfully stamped into provenance, and inert: pitfall #16
    with a paper trail arguing it worked.

    Raises rather than warns on failure. Compilation is the arm's performance
    claim; a run that silently falls back to eager is reporting throughput
    numbers that belong to a different configuration -- the same reasoning that
    made the torch.compile path stop swallowing its exceptions.
    """
    if not config.get("compile", {}).get("deepcompile"):
        return
    compile_fn = getattr(engine, "compile", None)
    if compile_fn is None:
        raise RuntimeError(
            "parallel.deepspeed.compile.enabled is set but this DeepSpeed engine "
            "has no compile(). DeepCompile needs deepspeed>=0.17; upgrade the "
            "[deepspeed] extra or set compile.enabled: false."
        )
    compile_fn()
    logger.info(
        "[DeepSpeed] DeepCompile active: passes=%s (engine.compile() called)",
        config["compile"].get("passes") or "default",
    )
