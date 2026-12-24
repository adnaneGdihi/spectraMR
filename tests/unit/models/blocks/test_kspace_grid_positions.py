"""The fixed k-space grid code: values, device and inference-mode safety of its cache, the stamp."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.blocks import kspace_grid_positions as mod
from spectramr.models.blocks.kspace_grid_positions import (
    ATTENTION_ARCH_VERSION_KEY,
    GridPositionalCode,
    grid_coordinate_planes,
    stamp_attention_arch,
    validate_positional,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _fresh_cache():
    mod._GRID_CODE_CACHE.clear()
    yield
    mod._GRID_CODE_CACHE.clear()


def test_unknown_positional_raises() -> None:
    assert validate_positional("kspace_grid", "X") == "kspace_grid"
    with pytest.raises(ValueError, match="unknown positional 'grid'"):
        validate_positional("grid", "X")


def test_planes_put_dc_at_n_over_2_with_ky_along_w() -> None:
    ky, kx, radius = grid_coordinate_planes(8, 12, torch.device("cpu"), torch.float32)
    assert float(ky[0, 6]) == 0.0 and float(ky[0, 0]) == -1.0
    assert float(kx[4, 0]) == 0.0 and float(kx[0, 0]) == -1.0
    assert float(radius[4, 6]) == 0.0 and float(radius.max()) == pytest.approx(1.0)
    assert (ky.std(0) == 0).all() and (kx.std(1) == 0).all()


def test_code_is_cached_per_grid_and_projected_row_major() -> None:
    code = GridPositionalCode(5)
    like = torch.zeros(1)
    out = code(4, 6, like)
    assert out.shape == (24, 5)
    assert grid_coordinate_planes(4, 6, like.device, like.dtype) is grid_coordinate_planes(
        4, 6, like.device, like.dtype
    )
    planes = grid_coordinate_planes(4, 6, like.device, like.dtype)
    torch.testing.assert_close(out[1 * 6 + 2], code.proj(planes[:, 1, 2]))


def test_projection_receives_gradient() -> None:
    code = GridPositionalCode(3)
    code(4, 4, torch.zeros(1)).pow(2).sum().backward()
    assert code.proj.weight.grad is not None and code.proj.weight.grad.abs().sum() > 0


def test_every_tensor_stays_on_the_input_device_including_a_cache_hit() -> None:
    from torch.utils._python_dispatch import TorchDispatchMode

    class _SameDevice(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            flat = torch.utils._pytree.tree_leaves((args, kwargs or {}))
            devices = {t.device for t in flat if isinstance(t, torch.Tensor) and t.dim() > 0}
            assert len(devices) <= 1, f"{func} mixes devices {devices}"
            return func(*args, **(kwargs or {}))

    code = GridPositionalCode(4).to("meta")
    like = torch.empty(1, device="meta")
    with _SameDevice():
        first = code(6, 8, like)
        second = code(6, 8, like)
    assert first.device.type == "meta" and second.device.type == "meta"
    assert all(t.device.type == "meta" for t in mod._GRID_CODE_CACHE.values())


def test_a_cache_filled_under_inference_mode_still_trains() -> None:
    code = GridPositionalCode(4)
    with torch.inference_mode():
        code(4, 4, torch.zeros(1))
    code(4, 4, torch.zeros(1)).sum().backward()
    assert code.proj.weight.grad is not None


def test_stamp_refuses_an_unversioned_checkpoint_and_loads_its_own() -> None:
    def build() -> nn.Module:
        m = nn.Linear(2, 2)
        stamp_attention_arch(m)
        return m

    saved = build().state_dict()
    build().load_state_dict(saved)
    old = {k: v for k, v in saved.items() if k != ATTENTION_ARCH_VERSION_KEY}
    with pytest.raises(ConfigurationError, match="attention architecture v1"):
        build().load_state_dict(old, strict=False)
