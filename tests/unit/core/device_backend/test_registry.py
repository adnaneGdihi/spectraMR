"""The device-backend layer: lookup, the three backends, and its first two consumers."""

from __future__ import annotations

import logging

import pytest
import torch

from spectramr.core.device_backend import (
    DeviceBackend,
    accelerator_backends,
    backend_for,
    current_accelerator_backend,
    memory_backend,
    oom_exceptions,
)
from spectramr.core.device_backend.cpu import CpuBackend
from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.core.device_backend.mps import MpsBackend
from spectramr.core.rng_state import capture_rng_state, restore_rng_state
from tests.utils.fake_cuda_backend import replace_backend


@pytest.mark.parametrize(
    ("spec", "expected"),
    [("cpu", CpuBackend), ("cuda", CudaBackend), ("cuda:3", CudaBackend), ("mps", MpsBackend)],
)
def test_backend_for_maps_a_device_type_to_its_backend(spec, expected) -> None:
    assert type(backend_for(spec)) is expected
    assert type(backend_for(torch.device(spec))) is expected


def test_an_unknown_device_type_raises_and_never_maps_to_cpu() -> None:
    with pytest.raises(ValueError, match="no device backend for device type 'meta'"):
        backend_for("meta")


def test_the_host_cpu_is_not_an_accelerator() -> None:
    assert [b.device_type for b in accelerator_backends()].count("cpu") == 0
    assert backend_for("cpu").is_accelerator is False


def test_replace_backend_refuses_a_non_backend_and_returns_the_previous_one() -> None:
    with pytest.raises(TypeError, match="expected a DeviceBackend"):
        replace_backend("cuda")  # type: ignore[arg-type]
    original = backend_for("cuda")
    assert replace_backend(original) is original


def test_cpu_backend_owns_one_device_and_round_trips_the_generator() -> None:
    cpu = CpuBackend()
    assert (cpu.device_count(), cpu.current_index(), cpu.is_available()) == (1, 0, True)
    cpu.manual_seed_all(5)
    saved = cpu.get_rng_state_all()
    first = torch.rand(3)
    cpu.set_rng_state_all(saved)
    assert torch.equal(first, torch.rand(3))
    with pytest.raises(IndexError, match="one device"):
        cpu.set_rng_state(saved[0], 1)


def test_mps_backend_uses_only_documented_torch_mps_calls(monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(torch.mps, "manual_seed", lambda s: calls.append(("seed", s)))
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: torch.zeros(1, dtype=torch.uint8))
    monkeypatch.setattr(torch.mps, "set_rng_state", lambda s: calls.append(("set", s.numel())))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    mps = MpsBackend()
    assert mps.device_count() == 1 and mps.rng_state_key is None
    mps.manual_seed_all(9)
    mps.set_rng_state_all(mps.get_rng_state_all())
    assert calls == [("seed", 9), ("set", 1)]
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert (mps.is_available(), mps.device_count()) == (False, 0)


def test_cuda_backend_delegates_each_call_to_torch_cuda(monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: calls.append(("seed", s)))
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [torch.zeros(1)])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda s: calls.append(("all", len(s))))
    monkeypatch.setattr(
        torch.cuda, "set_rng_state", lambda s, device=None: calls.append(("one", device))
    )
    cuda = CudaBackend()
    assert (cuda.is_available(), cuda.device_count(), cuda.current_index()) == (True, 4, 2)
    cuda.manual_seed_all(3)
    cuda.set_rng_state_all(cuda.get_rng_state_all())
    cuda.set_rng_state(torch.zeros(1))
    cuda.set_rng_state(torch.zeros(1), index=1)
    assert calls == [("seed", 3), ("all", 1), ("one", None), ("one", 1)]


def test_capture_rng_state_stores_each_backend_under_its_checkpoint_key(fake_cuda) -> None:
    state = capture_rng_state()
    assert set(state) == {"torch", "numpy", "python", "cuda", "cuda_device"}
    assert len(state["cuda"]) == 2 and state["cuda_device"] == 1


def test_restore_puts_each_device_state_back_through_the_backend(fake_cuda) -> None:
    saved = capture_rng_state()
    fake_cuda.manual_seed_all(123)
    assert not torch.equal(fake_cuda.get_rng_state_all()[0], saved["cuda"][0])
    restore_rng_state(saved)
    assert all(
        torch.equal(a, b) for a, b in zip(fake_cuda.get_rng_state_all(), saved["cuda"], strict=True)
    )
    assert ("set_rng_state_all", (2,)) in fake_cuda.calls


def test_a_peer_restore_sets_only_the_current_device(fake_cuda) -> None:
    saved = capture_rng_state()
    fake_cuda.calls.clear()
    restore_rng_state(saved, peer=True)
    assert fake_cuda.calls == [("set_rng_state", (None,))]


def test_a_device_count_mismatch_is_logged_and_not_restored(fake_cuda, caplog) -> None:
    saved = capture_rng_state()
    saved["cuda"] = saved["cuda"][:1]
    fake_cuda.calls.clear()
    with caplog.at_level(logging.WARNING):
        restore_rng_state(saved)
    assert fake_cuda.calls == []
    assert "1 CUDA RNG state(s) but this process sees 2 device(s)" in caplog.text


def test_a_state_without_the_cuda_entry_is_tolerated(fake_cuda) -> None:
    saved = capture_rng_state()
    del saved["cuda"], saved["cuda_device"]
    fake_cuda.calls.clear()
    restore_rng_state(saved)
    assert fake_cuda.calls == []


def test_seed_everything_seeds_every_accelerator_backend(fake_cuda) -> None:
    from spectramr.accelerator import seed_everything

    assert seed_everything(7, rank=2) == 9
    assert ("manual_seed_all", (9,)) in fake_cuda.calls


def test_every_backend_is_a_device_backend_subclass() -> None:
    for backend in (CpuBackend(), CudaBackend(), MpsBackend()):
        assert isinstance(backend, DeviceBackend)


# -- memory, synchronisation and out-of-memory ----------------------------------------------


def test_cuda_backend_memory_calls_go_to_torch_cuda(monkeypatch) -> None:
    calls: list[tuple] = []
    for name in ("memory_allocated", "max_memory_allocated", "memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda d=None, _n=name: calls.append((_n, d)) or 7)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(("empty_cache", None)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: calls.append(("sync", d)))
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda d=None: calls.append(("reset", d))
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (3, 9))
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda f, d=None: calls.append(("frac", f, d)),
    )
    props = type("P", (), {"total_memory": 123})()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d=None: props)
    cuda = CudaBackend()
    assert (cuda.memory_allocated(1), cuda.max_memory_allocated(), cuda.memory_reserved()) == (
        7,
        7,
        7,
    )
    cuda.empty_cache()
    cuda.synchronize(torch.device("cuda", 0))
    cuda.reset_peak_memory_stats(2)
    cuda.set_memory_fraction(0.5, 1)
    assert (cuda.total_memory(0), cuda.mem_get_info()) == (123, (3, 9))
    assert ("frac", 0.5, 1) in calls and ("reset", 2) in calls and ("empty_cache", None) in calls
    assert cuda.oom_exceptions() == (torch.cuda.OutOfMemoryError,)


def test_the_cpu_backend_refuses_to_invent_memory_numbers() -> None:
    cpu = CpuBackend()
    assert cpu.reports_memory is False
    cpu.synchronize()
    cpu.empty_cache()
    for call in (
        cpu.memory_allocated,
        cpu.max_memory_allocated,
        cpu.memory_reserved,
        cpu.reset_peak_memory_stats,
        cpu.total_memory,
        cpu.mem_get_info,
        lambda: cpu.set_memory_fraction(0.5),
    ):
        with pytest.raises(NotImplementedError, match="CpuBackend has no"):
            call()
    assert cpu.oom_exceptions() == ()


def test_mps_backend_reports_no_memory_and_refuses_what_it_cannot_verify() -> None:
    """torch.mps has no peak or total counters, so the memory features skip MPS (as they always did)."""
    mps = MpsBackend()
    assert mps.reports_memory is False
    assert mps.oom_exceptions() == ()  # a plain RuntimeError: no class to catch, never all of them
    for call in (
        mps.memory_allocated,
        mps.max_memory_allocated,
        mps.memory_reserved,
        mps.reset_peak_memory_stats,
        mps.total_memory,
        mps.mem_get_info,
    ):
        with pytest.raises(NotImplementedError, match="MpsBackend has no"):
            call()


def test_oom_exceptions_follow_the_device_and_an_empty_clause_catches_nothing(fake_cuda) -> None:
    from tests.utils.fake_cuda_backend import FakeOutOfMemoryError

    assert oom_exceptions("cuda") == (FakeOutOfMemoryError,)
    assert oom_exceptions("cpu") == ()
    assert FakeOutOfMemoryError in oom_exceptions()  # no device: every accelerator backend
    with pytest.raises(RuntimeError):
        try:
            raise RuntimeError("not an allocation failure")
        except oom_exceptions("cpu"):  # an empty tuple is inert, not a catch-all
            pytest.fail("an empty oom tuple must catch nothing")


def test_the_fake_backend_drives_an_oom_retry_path_on_a_cpu_node(fake_cuda) -> None:
    from tests.utils.fake_cuda_backend import FakeOutOfMemoryError

    attempts: list[int] = []

    def run(batch: int) -> int:
        attempts.append(batch)
        if batch > 2:
            raise FakeOutOfMemoryError("out of memory")
        return batch

    batch = 8
    while True:
        try:
            result = run(batch)
            break
        except oom_exceptions("cuda"):
            backend_for("cuda").empty_cache()
            batch //= 2
    assert (result, attempts) == (2, [8, 4, 2])
    assert [c for c in fake_cuda.calls if c[0] == "empty_cache"] == [("empty_cache", ())] * 2


def test_the_current_accelerator_follows_the_policy_order_and_is_none_on_a_cpu_node(
    monkeypatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert current_accelerator_backend() is None
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert current_accelerator_backend().device_type == "mps"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert current_accelerator_backend().device_type == "cuda"  # CUDA wins, as in auto


def test_a_backend_names_its_autocast_type_unless_it_is_unverified() -> None:
    assert CudaBackend().autocast_device_type() == "cuda"
    assert CpuBackend().autocast_device_type() == "cpu"
    with pytest.raises(NotImplementedError, match="MPS autocast and GradScaler"):
        MpsBackend().autocast_device_type()


def test_device_builds_the_torch_device_for_an_index_or_the_current_one(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert CudaBackend().device() == torch.device("cuda", 3)
    assert CudaBackend().device(1) == torch.device("cuda", 1)
    assert CpuBackend().device() == torch.device("cpu")
    assert MpsBackend().device() == torch.device("mps", 0)
    with pytest.raises(IndexError, match="one device"):
        CpuBackend().device(2)


def test_a_single_device_backend_refuses_any_other_index() -> None:
    for backend in (CpuBackend(), MpsBackend()):
        assert backend.single_device is True
        with pytest.raises(IndexError, match="has one device"):
            backend.device(3)
    assert CudaBackend().single_device is False


def test_each_backend_names_its_native_collective_backend() -> None:
    assert CudaBackend().collective_backend() == "nccl"
    assert CpuBackend().collective_backend() == "gloo"
    assert MpsBackend().collective_backend() == "gloo"


def test_memory_backend_is_none_where_nothing_can_report_memory() -> None:
    assert memory_backend("cpu") is None
    assert memory_backend(torch.device("cpu")) is None
    assert memory_backend("mps") is None  # torch.mps has no peak or total counters


def test_memory_backend_returns_the_backend_that_reports_memory(fake_cuda) -> None:
    assert memory_backend("cuda") is fake_cuda
    assert memory_backend(torch.device("cuda", 0)) is fake_cuda


def test_memory_backend_without_a_device_follows_the_current_accelerator(fake_cuda) -> None:
    assert memory_backend() is fake_cuda


def test_memory_backend_is_none_for_a_backend_that_is_not_available(fake_cuda, monkeypatch) -> None:
    monkeypatch.setattr(fake_cuda, "is_available", lambda: False)
    assert memory_backend("cuda") is None
    assert memory_backend() is None


def test_event_recording_is_a_cuda_capability_and_other_backends_say_so() -> None:
    with pytest.raises(NotImplementedError, match="record_event"):
        CpuBackend().record_event()
    with pytest.raises(NotImplementedError, match="record_event"):
        MpsBackend().record_event()
    assert type(CudaBackend()).record_event is not DeviceBackend.record_event
    assert CpuBackend().is_capturing() is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_cuda_event_waits_for_the_work_queued_before_it() -> None:
    backend = CudaBackend()
    x = torch.zeros(1 << 20, device="cuda")
    x += 1
    event = backend.record_event(x.device)
    event.synchronize()
    assert backend.is_capturing() is False
    assert float(x[0]) == 1.0


def test_a_side_stream_is_a_cuda_capability_and_other_backends_say_so() -> None:
    with pytest.raises(NotImplementedError, match="new_stream"):
        CpuBackend().new_stream()
    with pytest.raises(NotImplementedError, match="new_stream"):
        MpsBackend().new_stream()
    assert type(CudaBackend()).new_stream is not DeviceBackend.new_stream


def test_only_cuda_pins_host_memory() -> None:
    backends = (CudaBackend(), CpuBackend(), MpsBackend())
    assert {b.device_type for b in backends if b.pins_host_memory} == {"cuda"}


@pytest.mark.parametrize("method", ["init", "stream_handle", "device_name", "device_capability"])
@pytest.mark.parametrize("backend", [CpuBackend(), MpsBackend()], ids=["cpu", "mps"])
def test_a_backend_without_the_runtime_refuses_the_cuda_only_queries(backend, method) -> None:
    with pytest.raises(NotImplementedError, match=type(backend).__name__):
        getattr(backend, method)()
