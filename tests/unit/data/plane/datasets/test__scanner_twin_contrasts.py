"""The scans of one session side by side: in order, with linear algebra loaded before the threads."""

import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from spectramr.data.plane.datasets import _scanner_twin_contrasts as contrasts
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition
from spectramr.data.plane.datasets._scanner_twin_receive import SessionDrift


def test_linear_algebra_is_loaded_before_the_threads_start(monkeypatch):
    seen = []
    monkeypatch.setattr(contrasts, "_load_linalg", lambda pid, device: seen.append(device))
    backend = SimpleNamespace(set_device=lambda index: None)
    monkeypatch.setattr(contrasts, "backend_for", lambda device: backend)
    scanner = SimpleNamespace(
        config=SimpleNamespace(play_sum="tissues"),
        acquire=lambda anatomy, name, maps, now, lines, seed: (name, now.session.scan),
    )
    maps = SimpleNamespace(pd=torch.zeros(1))
    plays = [("t1w", 0, []), ("t2w", 1, [])]
    condition = Condition(*[None] * 6, session=SessionDrift(None, 0.0, 0.1))
    told = contrasts.acquire_all(scanner, "brain", maps, condition, plays)
    assert told == [("t1w", 0), ("t2w", 1)]
    assert seen == [torch.device("cpu")]


def test_loader_threads_load_linear_algebra_once(monkeypatch):
    calls = []

    def inv(matrix):
        calls.append(matrix)
        time.sleep(0.05)
        return matrix

    monkeypatch.setattr(torch.linalg, "inv", inv)
    contrasts._load_linalg.cache_clear()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(contrasts.load_linalg, [torch.device("cpu")] * 4))
    contrasts._load_linalg.cache_clear()
    assert len(calls) == 1
