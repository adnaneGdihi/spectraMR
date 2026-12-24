"""``normalised_grid`` equals the per-call ``linspace``/``meshgrid`` and is shared safely."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.digital_twin.grid import normalised_axis, normalised_grid


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("hw", [(8, 8), (7, 12), (1, 5)])
def test_grid_is_bit_equal_to_the_per_call_construction(dtype: torch.dtype, hw) -> None:
    h, w = hw
    ref = torch.meshgrid(
        torch.linspace(-1, 1, h, dtype=dtype), torch.linspace(-1, 1, w, dtype=dtype), indexing="ij"
    )
    got = normalised_grid(h, w, "cpu", dtype)
    assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(got, ref, strict=True))
    assert torch.equal(normalised_axis(w, "cpu", dtype), torch.linspace(-1, 1, w, dtype=dtype))


def test_none_dtype_is_the_default_dtype_and_keys_on_it() -> None:
    a = normalised_grid(6, 6, "cpu")
    assert a[0].dtype == torch.get_default_dtype()
    assert normalised_grid(6, 6, torch.device("cpu"), None)[0] is a[0]
    assert normalised_grid(6, 6, "cpu", torch.float64)[0] is not a[0]
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        assert normalised_grid(6, 6, "cpu")[0].dtype == torch.float64
    finally:
        torch.set_default_dtype(previous)


def test_a_grid_first_built_in_inference_mode_still_works_in_autograd() -> None:
    with torch.inference_mode():
        _, x = normalised_grid(5, 9, "cpu", torch.float32)
    w = torch.ones(1, requires_grad=True)
    (x.unsqueeze(0) ** 2 * w).sum().backward()
    assert w.grad is not None


def test_a_forward_call_leaves_the_cached_grids_untouched() -> None:
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    before = [t.clone() for t in normalised_grid(16, 16, "cpu", torch.float32)]
    twin = DigitalTwinSimulator(
        im_size=(16, 16),
        enable_b0=True,
        enable_b0_distortion=True,
        enable_gradient_nonlinearity=True,
        enable_motion=True,
        motion_type="elastic",
    )
    x = torch.complex(torch.randn(1, 1, 16, 16), torch.randn(1, 1, 16, 16))
    twin(x, snr_target=30.0, degradation_only=True, seed=0)
    assert all(
        torch.equal(a, b)
        for a, b in zip(normalised_grid(16, 16, "cpu", torch.float32), before, strict=True)
    )


def test_unindexed_accelerator_device_resolves_to_the_backends_current_device() -> None:
    from spectramr.infrastructure.physics.digital_twin.grid import _resolve
    from tests.utils.fake_cuda_backend import FakeCudaBackend, replace_backend

    previous = replace_backend(FakeCudaBackend(device_count=2, current=1))
    try:
        assert _resolve("cuda", None)[0] == torch.device("cuda", 1)
        assert _resolve("cpu", None)[0] == torch.device("cpu")
    finally:
        replace_backend(previous)
