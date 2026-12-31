"""The least recently used scan goes first, the bound is in bytes, and a scene's coils are one."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from spectramr.infrastructure.training.scan_cache import ScanCache


class _Scan(NamedTuple):
    measured: torch.Tensor
    reference: torch.Tensor
    mask: torch.Tensor
    noise_std: torch.Tensor
    coils: torch.Tensor
    shading: Any


def _make() -> _Scan:
    one = torch.ones(25)  # 100 bytes
    return _Scan(one.clone(), one.clone(), one.clone(), torch.ones(()), one.clone(), one.clone())


def test_the_least_recently_used_scan_goes_first_within_the_bytes() -> None:
    cache = ScanCache(3 * 204)
    for key in "abc":
        cache.get(key, "scene", _make)
    first = cache.get("a", "scene", _make)  # used again: "b" is now the oldest
    cache.get("d", "scene", _make)
    made: list[str] = []
    for key in "acdb":
        cache.get(key, "scene", lambda key=key: made.append(key) or _make())
    assert made == ["b"] and len(cache) == 3 and cache.bytes == 612
    assert first.reference.numel() == 0


def test_the_scans_of_a_scene_share_coils_and_shading() -> None:
    cache = ScanCache(10_000)
    first, second = cache.get("a", "scene", _make), cache.get("b", "scene", _make)
    other = cache.get("c", "another", _make)
    assert first.coils is second.coils and first.shading is second.shading
    assert other.coils is not first.coils
