"""``ESPIRiTSensitivityTransform`` as a Rust stage (``transforms::project::espirit_stage``). Not registered: the owner keeps the name.

``EspiritCacheCore`` checks ``loader_chain`` and ``cache_max_mb`` with the owner's messages and
holds the one per-instance map cache. The maps agree with the owner's ``estimate_csm_espirit``
to 1e-4 (complex64 estimate); a published-map mismatch raises the owner's message as its base
``ValueError``.

``cache_dir`` also keeps the maps on disk, for sets too large for memory: one checked file per
estimate, 8 bytes x coils x H x W each, never evicted. Name a node-local directory; ``$VARS``
are expanded, so ``/scratch/$SLURM_JOB_ID/maps`` is private to a job. Off by default.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.coil_keys import _KSPACE_KEYS
from spectramr.data.stage_common import stage_records


def _expanded(cache_dir: str | None) -> str | None:
    if cache_dir is None:
        return None
    path = os.path.expandvars(cache_dir)
    if "$" in path:
        raise ValueError(
            f"espirit_sensitivity cache_dir {cache_dir!r} names an environment variable that is "
            "not set."
        )
    return path


@register_transform(
    "espirit_sensitivity",
    randomness="none",
    placement="declared",
    produces=("sensitivity", "sensitivity_complex"),
    requires=(),
)
class ESPIRiTSensitivityTransform(NativeStage, Transform):
    _plane_stage = "ESPIRiTSensitivityTransform"
    LOADER_CHAIN_KWARG = "loader_chain"

    def __init__(
        self,
        acs_size: int = 24,
        kernel_size: int = 6,
        eigen_threshold: float = 0.95,
        keys: Sequence[str] = _KSPACE_KEYS,
        strict: bool = True,
        cache_max_mb: float | None = None,
        loader_chain: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        super().__init__()
        self.acs_size = int(acs_size)
        self.kernel_size = int(kernel_size)
        self.eigen_threshold = float(eigen_threshold)
        self.keys = tuple(keys)
        self.strict = bool(strict)
        self._native_cache = native.EspiritCacheCore(
            cache_max_mb, loader_chain, _expanded(cache_dir)
        )
        self.cache_dir = self._native_cache.cache_dir
        self.loader_chain = self._native_cache.loader_chain
        self.cache_max_mb = self._native_cache.cache_max_mb

    def _plane_options(self) -> dict[str, object]:
        return {
            "acs_size": self.acs_size,
            "kernel_size": self.kernel_size,
            "eigen_threshold": self.eigen_threshold,
            "keys": tuple(self.keys),
            "strict": self.strict,
            "cache": self._native_cache,
        }

    def disk_stats(self) -> dict[str, object] | None:
        """This process's disk-cache counts, None without a ``cache_dir``."""
        return self._native_cache.disk_stats()

    @property
    def cached_scans(self) -> int:
        return self._native_cache.cached_scans()

    applied_record = stage_records.espirit_record
