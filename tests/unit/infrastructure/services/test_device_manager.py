"""Tests for ``DeviceManager``.

Targets ``spectramr.infrastructure.services.device_manager``. Wraps
``DevicePolicy`` + a `torch.device` selection for clean DI consumption.

Categories:

- Construction: defaults to CPU when no preference; respects ``cpu``;
  CUDA preference falls back when CUDA is unavailable
- ``get_device`` returns the cached `torch.device`
- ``set_device``: rejects unknown strings; raises if CUDA requested
  without availability
- ``list_devices``: always lists ``"cpu"``
- ``move_to_device``: passes through the policy
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.services.device_manager import DeviceManager

# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_default_construction_follows_the_accelerated_run_contract(monkeypatch) -> None:
    """No preference → the SSOT picks: the accelerator when there is one, a raise when not.

    ``preferred_device=None`` used to fall back to CPU quietly; CPU now needs the caller
    (``preferred_device="cpu"``) or ``FORCE_CPU=true`` to ask for it.
    """
    from spectramr.core.compute_device import AcceleratorRequiredError

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False, raising=False)
    monkeypatch.delenv("FORCE_CPU", raising=False)
    with pytest.raises(AcceleratorRequiredError):
        DeviceManager()
    monkeypatch.setenv("FORCE_CPU", "true")
    assert DeviceManager().get_device().type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("FORCE_CPU")
    assert DeviceManager().get_device().type == "cuda"


def test_explicit_cpu_preference() -> None:
    """``preferred_device='cpu'`` → cpu device."""
    manager = DeviceManager(preferred_device="cpu")
    assert manager.get_device().type == "cpu"


# ---------------------------------------------------------------------------
# is_cuda_available
# ---------------------------------------------------------------------------


def test_is_cuda_available_matches_torch() -> None:
    """``is_cuda_available`` mirrors ``torch.cuda.is_available``."""
    manager = DeviceManager(preferred_device="cpu")
    assert manager.is_cuda_available() is torch.cuda.is_available()


# ---------------------------------------------------------------------------
# the device is decided once, by the accelerated-run contract
# ---------------------------------------------------------------------------


@pytest.fixture
def no_accelerator(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.delenv("FORCE_CPU", raising=False)


def test_a_cuda_request_without_cuda_raises_and_never_becomes_cpu(no_accelerator) -> None:
    from spectramr.core.compute_device import AcceleratorRequiredError

    with pytest.raises(AcceleratorRequiredError, match="CUDA is not available"):
        DeviceManager(preferred_device="cuda")


def test_auto_without_an_accelerator_raises_unless_cpu_was_dictated(
    no_accelerator, monkeypatch
) -> None:
    from spectramr.core.compute_device import AcceleratorRequiredError

    with pytest.raises(AcceleratorRequiredError):
        DeviceManager(preferred_device="auto")
    monkeypatch.setenv("FORCE_CPU", "true")
    assert DeviceManager(preferred_device="auto").get_device().type == "cpu"


def test_an_unknown_device_string_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unrecognized"):
        DeviceManager(preferred_device="tpu")


def test_a_cuda_index_beyond_the_visible_devices_raises(monkeypatch) -> None:
    from spectramr.core.compute_device import AcceleratorRequiredError

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert DeviceManager(preferred_device="cuda:1").get_device() == torch.device("cuda:1")
    with pytest.raises(AcceleratorRequiredError, match=r"2 CUDA device\(s\)"):
        DeviceManager(preferred_device="cuda:2")


def test_the_device_is_not_mutable_after_construction() -> None:
    """``set_device`` and ``list_devices`` were deleted: one decision, made once."""
    manager = DeviceManager(preferred_device="cpu")
    assert not hasattr(manager, "set_device")
    assert not hasattr(manager, "list_devices")


# ---------------------------------------------------------------------------
# move_to_device
# ---------------------------------------------------------------------------


def test_move_tensor_to_device() -> None:
    """``move_to_device`` returns the tensor on the manager's device."""
    manager = DeviceManager(preferred_device="cpu")
    tensor = torch.randn(2, 3)
    moved = manager.move_to_device(tensor)
    assert moved.device.type == "cpu"
    assert torch.equal(moved, tensor)


def test_a_run_that_resolved_its_device_names_its_own_pipeline(monkeypatch) -> None:
    """bootstrap passes its pipeline, so the contract's messages never say ``train`` for an infer run."""
    seen: list[str] = []
    from spectramr.core.compute_device import resolve_torch_device as real

    def spy(spec, *, pipeline, source):
        seen.append(pipeline)
        return real(spec, pipeline=pipeline, source=source)

    monkeypatch.setattr(
        "spectramr.infrastructure.services.device_manager.resolve_torch_device", spy
    )
    DeviceManager(preferred_device="cpu", pipeline="infer")
    assert seen == ["infer"]
