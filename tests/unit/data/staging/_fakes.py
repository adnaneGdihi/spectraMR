"""A stand-in for spectramr_io's staged bindings, and the helpers the background-copy tests share."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from spectramr.config.schemas.data import DataStagingConfigSchema
from spectramr.data.staging import background


class FakeIndex:
    """One file per item."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = [str(p) for p in paths]


class FakeNative:
    """The six bindings, with registrations kept in order."""

    DatasetIndex = FakeIndex

    def __init__(self) -> None:
        self.registered: list[tuple[str, str]] = []

    def staged_first_use(self, core: FakeIndex, order: list[int]) -> list[str]:
        return list(dict.fromkeys(core.paths[i] for i in order))

    def staged_identity(self, path: str) -> str:
        return str(os.stat(path).st_mtime_ns)

    def staged_register(self, source: str, at: str, identity: str) -> None:
        if self.staged_identity(source) != identity:
            raise ValueError("changed while it was copied")
        self.registered.append((source, at))

    def staged_clear(self) -> None:
        pass

    def staged_stats(self) -> list[tuple[str, int]]:
        return [("entries", len(self.registered))]


def _files(base: Path, n: int = 5) -> list[Path]:
    (base / "src").mkdir(parents=True, exist_ok=True)
    out = [base / "src" / f"f{i}.npy" for i in range(n)]
    for i, p in enumerate(out):
        np.save(p, np.full((8, 8), i, dtype=np.float32))
    return out


def _cfg(root: Path, **kw) -> DataStagingConfigSchema:
    kw = {"min_free_gb": 0.0, "when_full": "raise"} | kw
    return DataStagingConfigSchema(mode="node_local", when="during", root=str(root), **kw)


def _wait() -> dict:
    end = time.monotonic() + 20
    while time.monotonic() < end:
        got = background.snapshot()
        if got is not None and got["seconds"] is not None:
            return got
        time.sleep(0.01)
    raise AssertionError(f"copies did not finish: {background.snapshot()}")


def _pass(files: list[Path], order: list[int]) -> None:
    background.note_pass(SimpleNamespace(_core=FakeIndex(files)), [order])


def _before(root: Path, **kw):
    return _cfg(root, **kw).model_copy(update={"when": "before"})
