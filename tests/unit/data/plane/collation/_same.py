"""Bitwise comparison of two collated batches: same keys in the same order, same types, tensors
of the same dtype, shape and bytes (NaN payloads and -0.0 included)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr.data.plane", exc_type=ImportError)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def assert_same(got: Any, want: Any, where: str = "batch") -> None:
    if isinstance(want, torch.Tensor):
        assert isinstance(got, torch.Tensor), f"{where}: {type(got)}"
        assert (got.dtype, tuple(got.shape)) == (want.dtype, tuple(want.shape)), where
        assert torch.equal(bits(got), bits(want)), f"{where}: bytes differ"
    elif isinstance(want, np.ndarray):
        assert type(got) is type(want) and got.dtype == want.dtype, f"{where}: {type(got)}"
        assert got.shape == want.shape and got.tobytes() == want.tobytes(), f"{where}: bytes differ"
    elif isinstance(want, dict):
        assert isinstance(got, dict), f"{where}: {type(got)}"
        assert list(got) == list(want), f"{where}: keys {list(got)} != {list(want)}"
        for k in want:
            assert_same(got[k], want[k], f"{where}[{k!r}]")
    elif isinstance(want, (list, tuple)):
        assert type(got) is type(want) and len(got) == len(want), f"{where}: {got!r}"
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            assert_same(g, w, f"{where}[{i}]")
    else:
        assert got == want, f"{where}: {got!r} != {want!r}"


def raised(fn, *args) -> tuple[type, str]:
    with pytest.raises(Exception) as info:
        fn(*args)
    return info.type, str(info.value)
