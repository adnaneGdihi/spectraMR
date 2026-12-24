"""Stage and verify converted files before anything is published (PF7).

Each target is written as ``<stem>.converting.<ext>`` (the codec picks its format from
the extension, so the marker cannot be a trailing suffix) and read back through
``codecs.read``. Only when every target of the run compares equal, part by part, does
anything move (``migration.journal``); a failure unlinks the staged files and leaves
the run as it was.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.migration.plan import STAGING_DIR, STAGING_INFIX


class RoundTripMismatchError(RuntimeError):
    """A converted file did not read back equal to what was written."""


def staging_path(target: Path) -> Path:
    return target.parent / STAGING_DIR / f"{target.stem}{STAGING_INFIX}{target.suffix}"


def assert_same(a: Any, b: Any, where: str) -> None:
    """Raise unless ``b`` equals ``a`` in value, dtype and container type.

    Container types are compared strictly because a list where a tuple was saved breaks
    ``random.setstate`` at resume, long after this check would have passed.
    """
    if torch.is_tensor(a):
        if not torch.is_tensor(b):
            raise RoundTripMismatchError(f"round trip differs at {where}: not a tensor")
        try:
            torch.testing.assert_close(b, a, rtol=0, atol=0, equal_nan=True)
        except AssertionError as exc:
            raise RoundTripMismatchError(f"round trip differs at {where}: {exc}") from None
    elif isinstance(a, np.ndarray):
        if not (
            isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
        ):
            raise RoundTripMismatchError(f"round trip differs at {where}")
    elif isinstance(a, Mapping):
        if not isinstance(b, Mapping) or set(a) != set(b):
            raise RoundTripMismatchError(f"round trip differs at {where}: keys")
        for key in a:
            assert_same(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            raise RoundTripMismatchError(f"round trip differs at {where}: {type(b).__name__}")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same(x, y, f"{where}[{i}]")
    elif not (
        a == b
        or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
    ):
        raise RoundTripMismatchError(f"round trip differs at {where}: {a!r} != {b!r}")


def stage_and_verify(jobs: list[tuple[dict[str, Any], Path]]) -> list[tuple[Path, Path]]:
    """Write every state to its staging name and read it back; ``(staged, target)`` pairs."""
    staged: list[tuple[Path, Path]] = []
    try:
        for state, target in jobs:
            temp = staging_path(target)
            staged.append((temp, target))
            codecs.write(temp, state)
            assert_same(state, codecs.read(temp), target.name)
    except BaseException:
        if staged:  # created fresh for this attempt, codec temps included
            shutil.rmtree(staged[0][0].parent, ignore_errors=True)
        raise
    return staged


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seal(staged: list[tuple[Path, Path]]) -> dict[Path, str]:
    """Each staged file's sha256, after it and both directories are on disk.

    The journal is written next and is itself durable, so without this a power loss
    could keep the journal but not the data it vouches for.
    """
    digests = {}
    for temp, target in staged:
        digests[target] = sha256_of(temp)
        _fsync(temp)
    if staged:
        _fsync(staged[0][0].parent)
        _fsync(staged[0][1].parent)
    return digests


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()
