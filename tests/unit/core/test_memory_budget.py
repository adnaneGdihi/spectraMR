"""The memory-budget owner: the GPU cap, the budget arithmetic and the size search."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from spectramr.core import memory_budget as mb
from spectramr.core.compute_device import AcceleratorRequiredError

GIB = 2**30


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPECTRAMR_GPU_MEMORY_FRACTION", raising=False)
    monkeypatch.delenv("FORCE_CPU", raising=False)


def _fake_cuda(*, free: int, total: int, allocated: int, reserved: int):
    """Patch the torch.cuda queries the budget reads; nothing touches a real device."""
    return mock.patch.multiple(
        torch.cuda,
        is_available=mock.Mock(return_value=True),
        current_device=mock.Mock(return_value=0),
        mem_get_info=mock.Mock(return_value=(free, total)),
        memory_allocated=mock.Mock(return_value=allocated),
        memory_reserved=mock.Mock(return_value=reserved),
    )


class TestFraction:
    def test_default_is_the_cap_train_runs_already_applied(self) -> None:
        assert mb.resolve_gpu_memory_fraction() == pytest.approx(0.9)

    def test_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SPECTRAMR_GPU_MEMORY_FRACTION", "0.5")
        assert mb.resolve_gpu_memory_fraction() == pytest.approx(0.5)

    @pytest.mark.parametrize("bad", ["0", "-0.2", "1.5", "abc", ""])
    def test_invalid_values_raise(self, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
        monkeypatch.setenv("SPECTRAMR_GPU_MEMORY_FRACTION", bad)
        with pytest.raises(ValueError, match="SPECTRAMR_GPU_MEMORY_FRACTION"):
            mb.resolve_gpu_memory_fraction()


class TestCudaBudget:
    def test_queries_use_the_resolved_index(self) -> None:
        with _fake_cuda(free=GIB, total=GIB, allocated=0, reserved=0):
            mb.memory_budget_bytes("cuda")
            torch.cuda.mem_get_info.assert_called_once_with(torch.device("cuda", 0))

    def test_cap_binds(self) -> None:
        with _fake_cuda(free=12 * GIB, total=16 * GIB, allocated=1 * GIB, reserved=2 * GIB):
            got = mb.memory_budget_bytes("cuda", fraction=0.5)
        assert got == 8 * GIB - 1 * GIB

    def test_device_free_binds(self) -> None:
        # Another process holds most of the card: the cap allows 13.4 GiB, the device 1.5.
        with _fake_cuda(free=1 * GIB, total=16 * GIB, allocated=GIB, reserved=GIB + GIB // 2):
            got = mb.memory_budget_bytes("cuda")
        assert got == GIB + GIB // 2

    def test_cached_blocks_count_as_headroom(self) -> None:
        with _fake_cuda(free=0, total=16 * GIB, allocated=2 * GIB, reserved=6 * GIB):
            assert mb.memory_budget_bytes("cuda") == 4 * GIB

    def test_never_negative(self) -> None:
        with _fake_cuda(free=0, total=16 * GIB, allocated=15 * GIB, reserved=15 * GIB):
            assert mb.memory_budget_bytes("cuda", fraction=0.5) == 0

    def test_a_larger_fraction_cannot_exceed_the_enforced_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SPECTRAMR_GPU_MEMORY_FRACTION", "0.5")
        with _fake_cuda(free=16 * GIB, total=16 * GIB, allocated=GIB, reserved=GIB):
            assert mb.memory_budget_bytes("cuda", fraction=0.9) == 8 * GIB - GIB

    def test_env_fraction_is_used_when_none_given(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SPECTRAMR_GPU_MEMORY_FRACTION", "0.25")
        with _fake_cuda(free=16 * GIB, total=16 * GIB, allocated=0, reserved=0):
            assert mb.memory_budget_bytes("cuda") == 4 * GIB

    @pytest.mark.parametrize("bad", [0.0, -1.0, 1.01])
    def test_bad_fraction_raises(self, bad: float) -> None:
        with (
            _fake_cuda(free=GIB, total=GIB, allocated=0, reserved=0),
            pytest.raises(ValueError, match="fraction"),
        ):
            mb.memory_budget_bytes("cuda", fraction=bad)


class TestAcceleratedRunContract:
    def test_auto_without_cuda_raises(self) -> None:
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            pytest.raises(AcceleratorRequiredError),
        ):
            mb.memory_budget_bytes("auto")

    def test_explicit_cuda_without_cuda_raises_even_under_force_cpu(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FORCE_CPU", "true")
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            pytest.raises(AcceleratorRequiredError),
        ):
            mb.memory_budget_bytes("cuda")

    def test_force_cpu_gives_a_host_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FORCE_CPU", "true")
        vm = SimpleNamespace(available=10 * GIB)
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch("psutil.virtual_memory", return_value=vm),
        ):
            assert mb.memory_budget_bytes(None, fraction=0.5) == 5 * GIB

    def test_dictated_cpu_gives_a_host_budget(self) -> None:
        vm = SimpleNamespace(available=8 * GIB)
        with mock.patch("psutil.virtual_memory", return_value=vm):
            assert mb.memory_budget_bytes("cpu", fraction=0.25) == 2 * GIB


class TestApplyCap:
    def test_cuda_sets_the_resolved_fraction(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SPECTRAMR_GPU_MEMORY_FRACTION", "0.7")
        props = SimpleNamespace(total_memory=16 * GIB)
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device_count", return_value=2),
            mock.patch.object(torch.cuda, "set_per_process_memory_fraction") as setter,
            mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        ):
            assert mb.apply_gpu_memory_cap("cuda:1") == pytest.approx(0.7)
        setter.assert_called_once_with(pytest.approx(0.7), torch.device("cuda:1"))

    def test_bare_cuda_gets_the_current_index(self) -> None:
        """torch refuses an index-less device here; seen on a T500 before this mapping."""
        props = SimpleNamespace(total_memory=16 * GIB)
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=2),
            mock.patch.object(torch.cuda, "set_per_process_memory_fraction") as setter,
            mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        ):
            mb.apply_gpu_memory_cap("cuda")
        setter.assert_called_once_with(pytest.approx(0.9), torch.device("cuda", 2))

    @pytest.mark.parametrize(
        ("env", "limit", "want"), [("0.9", 4 * GIB, 0.25), ("0.1", 8 * GIB, 0.1)]
    )
    def test_limit_bytes_only_tightens(
        self, monkeypatch: pytest.MonkeyPatch, env: str, limit: int, want: float
    ) -> None:
        monkeypatch.setenv("SPECTRAMR_GPU_MEMORY_FRACTION", env)
        props = SimpleNamespace(total_memory=16 * GIB)
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device_count", return_value=2),
            mock.patch.object(torch.cuda, "set_per_process_memory_fraction") as setter,
            mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
        ):
            assert mb.apply_gpu_memory_cap("cuda:0", limit_bytes=limit) == pytest.approx(want)
        setter.assert_called_once_with(pytest.approx(want), torch.device("cuda", 0))

    def test_non_positive_limit_raises(self) -> None:
        with pytest.raises(ValueError, match="limit_bytes"):
            mb.apply_gpu_memory_cap("cpu", limit_bytes=0)

    def test_cpu_is_untouched(self, caplog: pytest.LogCaptureFixture) -> None:
        """No second [DEVICE] warning: bootstrap already warned when it resolved cpu."""
        with (
            caplog.at_level("WARNING"),
            mock.patch.object(torch.cuda, "set_per_process_memory_fraction") as setter,
        ):
            assert mb.apply_gpu_memory_cap("cpu", pipeline="train") is None
        setter.assert_not_called()
        assert not [r for r in caplog.records if "[DEVICE]" in r.getMessage()]

    def test_auto_without_cuda_raises(self) -> None:
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            pytest.raises(AcceleratorRequiredError),
        ):
            mb.apply_gpu_memory_cap("auto")


class TestMaxFitting:
    def test_largest_fitting_candidate(self) -> None:
        assert mb.max_fitting([64, 256, 128, 512], lambda s: s * s, budget_bytes=128 * 128) == 128

    def test_stops_at_the_first_failure(self) -> None:
        seen: list[int] = []

        def cost(size: int) -> int:
            seen.append(size)
            return size

        assert mb.max_fitting([1, 2, 4, 8, 16], cost, budget_bytes=5) == 4
        assert seen == [1, 2, 4, 8]

    def test_duplicates_and_order_do_not_matter(self) -> None:
        assert mb.max_fitting([8, 2, 8, 4], lambda s: s, budget_bytes=100) == 8

    def test_nothing_fits_raises(self) -> None:
        with pytest.raises(mb.MemoryBudgetError, match="smallest candidate 4"):
            mb.max_fitting([4, 8], lambda s: s, budget_bytes=3)

    def test_empty_candidates_raise(self) -> None:
        with pytest.raises(ValueError, match="at least one candidate"):
            mb.max_fitting([], lambda s: s, budget_bytes=3)


def test_bootstrap_applies_the_cap_on_the_resolved_device() -> None:
    """The cap is applied by the production path, not merely defined (non-negotiable 16)."""
    import inspect

    from spectramr import bootstrap

    src = inspect.getsource(bootstrap.build_container)
    assert "apply_gpu_memory_cap(decision.device, pipeline=pipeline)" in src
