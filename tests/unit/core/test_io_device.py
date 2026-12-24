"""The run's accelerator handed to spectramr_io: served types, the cuda-feature check, the stamp."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from spectramr.core import compute_device, io_device


def _cuda_wheel(monkeypatch, built: bool) -> None:
    monkeypatch.setattr(io_device, "cuda_feature_built", lambda: built)


def test_served_types_are_cpu_and_cuda():
    assert io_device.IO_DEVICE_TYPES == ("cpu", "cuda")


def test_degrade_seam_reads_the_same_owner():
    from spectramr.infrastructure.physics import degrade_seam

    assert degrade_seam.DEVICE_TYPES is io_device.IO_DEVICE_TYPES


def test_a_type_with_no_io_backend_raises_by_name():
    assert io_device.io_device("cpu").type == "cpu"
    with pytest.raises(NotImplementedError, match="'meta'"):
        io_device.io_device("meta")


def test_cuda_on_a_cuda_less_wheel_raises(monkeypatch):
    _cuda_wheel(monkeypatch, False)
    with pytest.raises(RuntimeError, match="without the cuda feature"):
        io_device.require_io_serves("cuda:0")


def test_cpu_and_cuda_wheel_pass(monkeypatch):
    _cuda_wheel(monkeypatch, False)
    assert io_device.require_io_serves("cpu") == torch.device("cpu")
    _cuda_wheel(monkeypatch, True)
    assert io_device.require_io_serves("cuda:1") == torch.device("cuda:1")


def test_the_resolver_hands_its_device_to_io(monkeypatch):
    # Planted violation: a cuda run resolved on a cuda-less wheel must not reach the first op.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    _cuda_wheel(monkeypatch, False)
    with pytest.raises(RuntimeError, match="without the cuda feature"):
        compute_device.resolve_torch_device("cuda", pipeline="train")
    _cuda_wheel(monkeypatch, True)
    assert compute_device.resolve_torch_device("cuda", pipeline="train").device == "cuda"


def test_provenance_stamp(monkeypatch):
    _cuda_wheel(monkeypatch, False)
    assert io_device.accelerator_provenance(None)["state"] == "absent"
    cuda = io_device.accelerator_provenance("cuda:0")
    assert (cuda["device_type"], cuda["io_backend"], cuda["served"]) == ("cuda", "cuda", False)
    assert io_device.accelerator_provenance("cpu")["served"] is True
    assert io_device.accelerator_provenance("meta")["io_backend"] is None


def test_kernels_are_kept_under_the_cache_root_on_cuda_only(monkeypatch, tmp_path):
    from spectramr.core import native_extension

    gpu = native_extension.extension_submodule("test", "gpu")
    kept: list = []
    monkeypatch.setattr(gpu, "set_kernel_cache", kept.append)
    monkeypatch.chdir(tmp_path)
    io_device.keep_compiled_kernels("cpu", tmp_path)
    assert kept == []
    io_device.keep_compiled_kernels("cuda:0", Path("cache"))  # the extension refuses a relative one
    assert kept == [tmp_path / "cache" / "spectramr_io_kernels"]
