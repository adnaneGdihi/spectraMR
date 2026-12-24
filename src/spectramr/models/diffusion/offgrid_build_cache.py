"""On-disk cache of an off-grid process's deterministic build products (DCF, coverage).

At 256x256 a spiral process spent minutes in its per-rung density solve while the GPU
sat idle, and every audit twin built it again. Those products are a pure function of the
trajectory, the prefix ladder, the density settings and the estimator code, so one file
per build, keyed by a digest of all of them, lets the next
build read them back bit for bit. Files live under ``cache_root()`` and are published
atomically by the native ``.pt`` writer, so concurrent ranks never read a partial file.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from torch import Tensor

from spectramr.shared.utils.safe_io import safe_torch_load

__all__ = [
    "ESTIMATOR_VERSION",
    "OffGridBuildCacheError",
    "build_cache_key",
    "build_identity",
    "load_or_build",
    "read_build",
    "write_build",
]

_SUBDIR = "offgrid_process_build"
_FORMAT = 1
#: Bump whenever the DCF solve or the coverage rule changes a value; a stale file would
#: otherwise be served for a build the current code no longer produces. 3: on-sample or
#: locally Nyquist-dense coverage replaced nearest-bin rounding. 4: the spiral DCF is the NUFFT
#: owner's prefix solve.
ESTIMATOR_VERSION = 4


class OffGridBuildCacheError(ValueError):
    """A cache file does not hold the build its name gives."""


def build_cache_key(identity: Mapping[str, object], tensors: Mapping[str, Tensor]) -> str:
    """Digest of the scalar build identity and the exact bytes of every input tensor."""
    digest = hashlib.sha256()
    header = {"format": _FORMAT, "estimator": ESTIMATOR_VERSION, "identity": dict(identity)}
    digest.update(json.dumps(header, sort_keys=True, default=str).encode())
    for name in sorted(tensors):
        value = tensors[name].detach().cpu().contiguous()
        digest.update(f"{name}|{value.dtype}|{tuple(value.shape)}".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _cache_file(root: str | Path, key: str) -> Path:
    return Path(root) / _SUBDIR / f"{key}.pt"


def read_build(root: str | Path, key: str) -> dict[str, Tensor] | None:
    """The products stored under ``key``, or ``None`` when no file is there."""
    path = _cache_file(root, key)
    if not path.is_file():
        return None
    payload = safe_torch_load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != _FORMAT or payload.get("key") != key:
        raise OffGridBuildCacheError(f"{path} does not hold the build its name gives ({key[:12]}).")
    return dict(payload["products"])


def write_build(root: str | Path, key: str, products: Mapping[str, Tensor]) -> Path:
    """Publish ``products`` under ``key`` atomically; the file is named by the key."""
    path = _cache_file(root, key)
    payload = {
        "format": _FORMAT,
        "key": key,
        "products": {k: v.detach().cpu().contiguous() for k, v in products.items()},
    }
    from spectramr.data.plane.writers.service import WRITER

    WRITER.write_payload(path, payload)
    return path


def build_identity(process) -> dict | None:
    """Every scalar the products depend on; ``None`` (no caching) without a DCF identity."""
    dcf_identity = process._dcf_identity()
    if dcf_identity is None:
        return None
    from spectramr.infrastructure.physics.nufft import dispatch

    return {
        "process": f"{type(process).__module__}.{type(process).__qualname__}",
        "im_size": list(process.im_size),
        "samples_per_unit": int(process.samples_per_unit),
        "trajectory_extent": process.trajectory_extent,
        "phase_encode_axis": process.phase_encode_axis,
        "dcf": dcf_identity,
        **dispatch.kernel_identity(process.nufft.nufft_backend),
    }


def load_or_build(process, raw: Tensor, units: Tensor) -> dict[str, Tensor]:
    """``dcf`` and ``grid_coverage`` (bool): read under the key, else built and published.

    ``process`` has its ``trajectory`` and ``sample_masks`` registered already; ``raw`` is the
    unscaled trajectory the DCF solve reads.
    """
    from spectramr.core.env import cache_root

    identity = build_identity(process)
    key = None
    if identity is not None:
        key = build_cache_key(
            identity, {"raw": raw, "trajectory": process.trajectory, "units": units}
        )
        cached = read_build(cache_root(), key)
        if cached is not None:
            return cached
    dcf = process._build_dcf(raw, process.sample_masks)
    coverage = process._build_grid_coverage()
    built = {"dcf": dcf, "grid_coverage": coverage > 0}
    if key is not None:
        write_build(cache_root(), key, built)
    return built
