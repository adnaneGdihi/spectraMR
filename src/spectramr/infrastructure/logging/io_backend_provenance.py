"""The ``io_backend`` provenance block: what the ``spectramr_io`` extension did for this run.

One owner for train, validate and infer; every value is read through
``spectramr.core.native_extension``. The precision plan is stamped as ``data_precision`` by its own owner. An entry the installed build cannot answer is stamped
``{"state": "absent", "reason": ...}``, never skipped, and a probe that raises is stamped
``{"state": "error", ...}``, so absent and failed stay distinguishable from a value.
"""

from __future__ import annotations

import logging
from typing import Any

from spectramr.core import native_extension, native_runtime
from spectramr.core.device_backend import backend_for
from spectramr.core.io_device import accelerator_provenance

ABSENT = "absent"
ERROR = "error"
UNAVAILABLE = "unavailable"
USER = "io_backend provenance"
_logger = logging.getLogger(__name__)

# Each is a no-argument call on the extension, stamped under its own name.
_PROBES: tuple[str, ...] = (
    "cpu_features",
    "mkl_provenance",
    "backend_provenance",
    "gpu_provenance",
    "gpu_status",
    "reader_cache_provenance",
    "reader_cache_stats",
)


def _state(state: str, reason: str) -> dict[str, str]:
    return {"state": state, "reason": reason}


def _plain(value: Any) -> Any:
    """JSON-ready: a list of ``(name, text)`` pairs becomes a mapping, other tuples lists."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        if value and all(
            isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], str) for p in value
        ):
            return {k: _plain(v) for k, v in value}
        return [_plain(v) for v in value]
    return value


def _failure(exc: Exception) -> dict[str, str]:
    """``unavailable``: the build cannot open MKL and falls back to nothing; else ``error``."""
    try:
        unavailable = native_extension.extension_for(USER, ["NativeMklUnavailable"])
        if isinstance(exc, unavailable.NativeMklUnavailable):
            return _state(UNAVAILABLE, f"{type(exc).__name__}: {exc}")
    except ImportError:
        pass
    return _state(ERROR, f"{type(exc).__name__}: {exc}")


def _probes() -> dict[str, Any]:
    """Every :data:`_PROBES` entry; reader-cache stats follow a read-ahead flush so they count it."""
    out: dict[str, Any] = {}
    for symbol in _PROBES:
        try:
            ext = native_extension.extension_for(USER, [symbol])
            if symbol == "reader_cache_stats":
                native_extension.extension_for(USER, ["reader_cache_flush_readahead"])
                ext.reader_cache_flush_readahead()
            out[symbol] = _plain(getattr(ext, symbol)())
        except ImportError as exc:
            out[symbol] = _state(ABSENT, str(exc))
        except Exception as exc:  # a stamped state, never a lost block
            out[symbol] = _failure(exc)
    return out


def _gpu_topology(device: str | None) -> Any:
    """NUMA node and local CPUs of the run's CUDA device (the CPUs the loader should sit on)."""
    if device is None:
        return _state(ABSENT, "no run device given")
    import torch

    try:
        dev = torch.device(device)
    except (TypeError, RuntimeError):
        return _state(ABSENT, f"run device {device!r} is not a torch device")
    backend = backend_for(dev)
    if not backend.is_accelerator:
        return _state(ABSENT, f"run device {device!r} is not an accelerator")
    try:
        ext = native_extension.extension_for(USER, ["gpu_numa_node", "gpu_local_cpus"])
    except ImportError as exc:
        return _state(ABSENT, str(exc))
    try:
        dev = backend.device(dev.index)
        return {"numa_node": ext.gpu_numa_node(dev), "local_cpus": list(ext.gpu_local_cpus(dev))}
    except Exception as exc:
        return _failure(exc)


def _op_coverage() -> Any:
    """Rows of the op table lacking a CPU or CUDA entry (empty: every op has both)."""
    try:
        module = native_extension.extension_submodule(USER, "coverage", ["violations"])
    except ImportError as exc:
        return _state(ABSENT, str(exc))
    try:
        return list(module.violations())
    except Exception as exc:
        return _state(ERROR, f"{type(exc).__name__}: {exc}")


def _plane_stage_rows() -> Any:
    """The census shapes and the stage-table rows this build knows (what a stage name may be)."""
    try:
        ext = native_extension.extension_for(USER, ["plane_stage_census_rows"])
        shapes, rows = ext.plane_stage_census_rows()
    except ImportError as exc:
        return _state(ABSENT, str(exc))
    except Exception as exc:
        return _failure(exc)
    return {"shapes": list(shapes), "rows": list(rows)}


def _threads() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("num_threads", "resolve_threads"):
        try:
            ext = native_extension.extension_for(USER, [name])
            out[name] = getattr(ext, name)(*((None,) if name == "resolve_threads" else ()))
        except ImportError as exc:
            out[name] = _state(ABSENT, str(exc))
        except Exception as exc:
            out[name] = _failure(exc)
    return out


def _compiled_features() -> Any:
    """Cargo features of the installed wheel; a failed read is stamped and logged as an error."""
    try:
        ext = native_extension.extension_for(USER, ["compiled_features"])
        return list(ext.compiled_features())
    except ImportError as exc:
        entry = _state(ABSENT, str(exc))
    except Exception as exc:
        entry = _failure(exc)
    _logger.error("cannot read spectramr_io compiled features: %s", entry["reason"])
    return entry


def _extension_version() -> Any:
    try:
        version = native_extension.extension_version()
        native_extension.extension_for(USER)
    except ImportError as exc:
        return _state(ABSENT, str(exc))
    return (
        version if version is not None else _state(ABSENT, "no spectramr-io distribution metadata")
    )


def _extension_build() -> Any:
    try:
        build = native_extension.extension_build()
    except Exception as exc:
        return _failure(exc)
    return build or _state(ABSENT, "no spectramr-io distribution metadata")


def stamp_plane_digest(block: dict[str, Any], data_split: Any) -> None:
    """Point ``plane_spec_digest`` at ``data_split.plane`` (the one owner of the digest) once built."""
    plane = data_split.get("plane") if isinstance(data_split, dict) else None
    digest = plane.get("plane_spec_digest") if isinstance(plane, dict) else None
    if digest is not None:
        block["plane_spec_digest"] = digest


def stamp_degradation(block: dict[str, Any]) -> None:
    """End of run: the last call per degradation axis or chain the seam ran (empty: none ran)."""
    try:
        from spectramr.infrastructure.physics.degrade_seam import degrade_provenance

        block["degradation"] = degrade_provenance()
    except ImportError as exc:
        block["degradation"] = _state(ABSENT, str(exc))


def io_backend_provenance(device: str | None = None) -> dict[str, Any]:
    """The block, built once per run (the plane digest follows with the data build)."""
    block: dict[str, Any] = {
        "extension_version": _extension_version(),
        "extension_build": _extension_build(),
        **_probes(),
    }
    block["compiled_features"] = _compiled_features()
    block["accelerator"] = accelerator_provenance(device)
    block["gpu_topology"] = _gpu_topology(device)
    block["plane_stage_rows"] = _plane_stage_rows()
    block["runtime_config"] = native_runtime.applied()
    block["op_coverage"] = _op_coverage()
    block["threads"] = _threads()
    block["plane_spec_digest"] = _state(ABSENT, "no plane spec at stamp time")
    return block


__all__ = ["ABSENT", "ERROR", "UNAVAILABLE", "io_backend_provenance", "stamp_degradation", "stamp_plane_digest"]
