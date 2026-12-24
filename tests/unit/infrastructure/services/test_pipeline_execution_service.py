"""The 3D execution service caps GPU memory only through ``core.memory_budget``."""

from __future__ import annotations

from unittest import mock

import torch

from spectramr.infrastructure.services import pipeline_execution_service as pes


def _service() -> pes.PipelineExecutionService:
    return pes.PipelineExecutionService(device_policy=mock.Mock(), memory_optimizer=mock.Mock())


def test_memory_limit_goes_through_the_owner() -> None:
    ctx = pes.ExecutionContext(execution_id="x", device=torch.device("cpu"), memory_limit=1 << 30)
    with (
        mock.patch.object(pes, "apply_gpu_memory_cap") as cap,
        mock.patch.object(torch.cuda, "set_per_process_memory_fraction") as raw,
        _service()._setup_execution_environment(ctx),
    ):
        pass
    cap.assert_called_once_with(torch.device("cpu"), pipeline="infer", limit_bytes=1 << 30)
    raw.assert_not_called()


def test_no_limit_leaves_the_cap_alone() -> None:
    ctx = pes.ExecutionContext(execution_id="x", device=torch.device("cpu"))
    with (
        mock.patch.object(pes, "apply_gpu_memory_cap") as cap,
        _service()._setup_execution_environment(ctx),
    ):
        pass
    cap.assert_not_called()


def test_the_second_cap_writer_is_gone() -> None:
    assert not hasattr(pes.BasicMemoryOptimizer, "optimize_for_limit")


def test_a_device_policy_failure_raises_instead_of_falling_back() -> None:
    import pytest

    policy = mock.Mock()
    policy.move_to_device.side_effect = RuntimeError("policy broke")
    service = pes.PipelineExecutionService(device_policy=policy, memory_optimizer=mock.Mock())
    with pytest.raises(RuntimeError, match="policy broke"):
        service._move_to_device(torch.ones(1), torch.device("cpu"))
