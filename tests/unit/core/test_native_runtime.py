"""Run-start configuration of the native thread pool and compute backend."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.core import native_runtime as rt


def _fake(monkeypatch, **fns):
    calls: list[tuple] = []
    ext = SimpleNamespace(
        __name__="fake_io",
        set_num_threads=lambda n: calls.append(("threads", n)),
        num_threads=lambda: 7,
        set_backend=lambda b, c: calls.append(("backend", b, c)),
    )
    for k, v in fns.items():
        setattr(ext, k, v)
    monkeypatch.setattr(rt.native_extension, "spectramr_io", ext)
    monkeypatch.setitem(rt._applied, "threads", None)
    monkeypatch.setitem(rt._applied, "backend", None)
    return calls


def test_threads_reach_the_extension_and_are_stamped(monkeypatch):
    calls = _fake(monkeypatch)
    assert rt.configure_threads(4) is True
    assert calls == [("threads", 4)]
    assert rt.applied()["threads"] == {"requested": 4, "applied": True}


def test_torch_threads_are_sized_by_the_same_call(monkeypatch):
    _fake(monkeypatch)
    seen: list[int] = []
    monkeypatch.setattr(rt.torch, "set_num_threads", seen.append)
    rt.configure_threads(3)
    assert seen == [3]


def test_a_pool_started_earlier_is_reported_not_resized(monkeypatch, caplog):
    def started(n):
        raise RuntimeError(
            "thread count already initialised by an earlier call; set it once, first"
        )

    _fake(monkeypatch, set_num_threads=started)
    assert rt.configure_threads(2) is False
    assert rt.applied()["threads"] == {"requested": 2, "applied": False}
    assert "keeps 7 threads" in caplog.text


def test_another_extension_error_propagates(monkeypatch):
    def bad(n):
        raise RuntimeError("RAYON_NUM_THREADS is not a count")

    _fake(monkeypatch, set_num_threads=bad)
    with pytest.raises(RuntimeError, match="not a count"):
        rt.configure_threads(2)


def test_a_non_positive_count_raises(monkeypatch):
    _fake(monkeypatch)
    with pytest.raises(ValueError, match=">= 1"):
        rt.configure_threads(0)


def test_nothing_asked_leaves_the_backend_alone(monkeypatch):
    calls = _fake(monkeypatch)
    assert rt.configure_backend({}) is None
    assert calls == [] and rt.applied()["backend"] is None


def test_backend_and_cbwr_are_applied_and_stamped(monkeypatch):
    calls = _fake(monkeypatch)
    env = {"SPECTRAMR_IO_BACKEND": "mkl", "SPECTRAMR_IO_MKL_CBWR": "fastest"}
    assert rt.configure_backend(env) == ("mkl", "fastest")
    assert calls == [("backend", "mkl", "fastest")]
    assert rt.applied()["backend"] == {"backend": "mkl", "cbwr": "fastest"}


def test_cbwr_defaults_to_avx2():
    assert rt.resolve_backend({"SPECTRAMR_IO_BACKEND": "auto"}) == ("auto", "avx2")


@pytest.mark.parametrize(
    "env",
    [
        {"SPECTRAMR_IO_BACKEND": "cuda"},
        {"SPECTRAMR_IO_BACKEND": "mkl", "SPECTRAMR_IO_MKL_CBWR": "sse"},
        {"SPECTRAMR_IO_MKL_CBWR": "avx2"},
    ],
)
def test_an_unknown_value_raises(env):
    with pytest.raises(ValueError, match="SPECTRAMR_IO_"):
        rt.resolve_backend(env)


@pytest.mark.parametrize("value", ["fastest", "avx2", ""])
def test_the_retired_cbwr_name_raises_naming_the_new_one(value):
    env = {"SPECTRAMR_IO_BACKEND": "mkl", "SPECTRAMR_IO_CBWR": value}
    with pytest.raises(ValueError, match="retired: set SPECTRAMR_IO_MKL_CBWR"):
        rt.resolve_backend(env)


def test_the_block_stamps_what_was_asked(monkeypatch):
    from spectramr.infrastructure.logging import io_backend_provenance as mod

    _fake(monkeypatch)
    rt.configure_threads(3)
    assert mod.io_backend_provenance()["runtime_config"]["threads"]["requested"] == 3
