"""The tapes of the frozen twins (``_frozen_twin``): one ``.npz`` per test module, sharded
under the repository's 500 KB file limit, its blobs deduplicated by content."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

GOLDENS = Path(__file__).parent / "twin_goldens"
#: The vectorised kernels round differently per CPU capability, so a value the test computes
#: (an exp, a matmul) differs by an ulp between AVX2 and AVX-512 nodes. AVX2 tapes sit in
#: ``twin_goldens/``; another capability keeps only the modules whose tapes differ, in
#: ``twin_goldens/<capability>/``, and falls back to the AVX2 tape for the rest.
BASE_CAPABILITY = "AVX2"
CAPABILITY = torch.backends.cpu.get_cpu_capability()
_HOME = GOLDENS if CAPABILITY == BASE_CAPABILITY else GOLDENS / CAPABILITY.lower()
_PLANE_TESTS = Path(__file__).parent


class _Tape:
    def __init__(self, events: list | None = None) -> None:
        self.events = [] if events is None else events
        self.pos = 0
        self.abandoned = False


class _Store:
    """The tapes of one test module, read from one ``.npz``."""

    def __init__(self, module_file: str) -> None:
        rel = Path(module_file).resolve().relative_to(_PLANE_TESTS)
        name = "__".join(rel.with_suffix("").parts) + ".npz"
        self.path = _HOME / name
        self.tapes: dict[str, _Tape] = {}
        self.seen: dict[str, int] = {}
        self.blobs: Any = []
        # A module that only imports a proxy and never calls it has no tape and no file.
        if not self.path.exists():
            self.path = GOLDENS / name
        if self.path.exists():
            self.blobs = _Shards(self.path)
            raw = json.loads(bytes(self.blobs["tapes"]).decode())
            self.tapes = {k: _Tape(v) for k, v in raw.items()}

    def tape(self, key: str) -> _Tape:
        if key not in self.tapes:
            raise LookupError(f"{self.path.name}: no tape {key!r}")
        return self.tapes[key]


class _Shards:
    """The arrays of ``<module>.npz`` and its ``<module>.<n>.npz`` shards, by name."""

    def __init__(self, path: Path) -> None:
        self._files = [
            np.load(path),
            *(np.load(p) for p in sorted(path.parent.glob(path.stem + ".*.npz"))),
        ]

    def __getitem__(self, key: str) -> np.ndarray:
        for f in self._files:
            if key in f.files:
                return f[key]
        raise KeyError(key)


_STORES: dict[str, _Store] = {}


def store_for(module_file: str) -> _Store:
    if module_file not in _STORES:
        _STORES[module_file] = _Store(module_file)
    return _STORES[module_file]
