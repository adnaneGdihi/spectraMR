"""The twin provider: one twin per in-plane size, and reads from the twin that ran."""

from __future__ import annotations

import functools
import pickle
import random

import pytest
import torch

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.infrastructure.physics.digital_twin.provider import (
    KwargsTwinBuild,
    TwinProvider,
)
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

KWARGS = {"enable_b0": True, "enable_b1": True, "enable_motion": False}


def _reseed(seed: int) -> None:
    """Both RNGs a twin call reads: the host ``random`` picks its seed-plan call index."""
    torch.manual_seed(seed)
    random.seed(seed)


def _image(h: int, w: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.rand(2, 1, h, w, generator=g), torch.rand(2, 1, h, w, generator=g))


def test_a_call_at_the_declared_size_matches_the_twin_built_directly() -> None:
    _reseed(0)
    provider = TwinProvider(KwargsTwinBuild(KWARGS), size=(16, 12))
    _reseed(1)
    got = provider(_image(16, 12))
    _reseed(0)
    twin = DigitalTwinSimulator(**KWARGS, im_size=(16, 12))
    _reseed(1)
    want = twin(_image(16, 12))
    for a, b in zip(got, want, strict=True):
        assert torch.equal(a, b)


def test_each_size_gets_one_twin_and_reads_follow_the_twin_that_ran() -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS), size=(16, 12))
    assert provider.marker_mask.shape[-2:] == (16, 12)
    out, _prior, _clean = provider(_image(20, 24))
    assert out.shape[-2:] == (20, 24)
    assert provider.marker_mask.shape[-2:] == (20, 24)
    assert provider.ran is provider.for_size((20, 24))
    provider(_image(16, 12))
    assert provider.marker_mask.shape[-2:] == (16, 12)
    assert sorted(provider.twins) == ["16x12", "20x24"]


def test_an_unsized_provider_refuses_a_read_before_any_call() -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS))
    with pytest.raises(RuntimeError, match="run no twin yet"):
        getattr(provider, "marker_mask", None)
    provider(_image(8, 8))
    assert provider.marker_mask.shape[-2:] == (8, 8)


def test_a_factory_that_ignores_the_requested_size_is_refused() -> None:
    provider = TwinProvider(lambda _size: DigitalTwinSimulator(im_size=(8, 8)))
    with pytest.raises(ValueError, match="returned im_size"):
        provider.for_size((16, 16))


def test_a_hold_reaches_a_twin_built_while_it_is_held() -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS), size=(8, 8))
    with provider.isolated("b0"):
        late = provider.for_size((12, 12))
        assert provider.for_size((8, 8))._isolated_axis == "b0"
        assert late._isolated_axis == "b0"
    assert all(t._isolated_axis is None for t in provider.twins.values())


def test_the_state_dict_carries_no_rebuilt_buffers() -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS), size=(8, 8))
    assert provider.state_dict() == {}


def test_a_pre_provider_checkpoint_loads_and_a_foreign_one_is_refused() -> None:
    legacy = DigitalTwinSimulator(**KWARGS, im_size=(8, 10))
    state = {f"embedder.{n}": b.clone() for n, b in legacy.embedder.named_buffers()}
    TwinProvider(KwargsTwinBuild(KWARGS)).load_state_dict(state, strict=True)

    state["embedder.marker_template"] = torch.zeros_like(state["embedder.marker_template"])
    with pytest.raises(ValueError, match="configured"):
        TwinProvider(KwargsTwinBuild(KWARGS)).load_state_dict(state, strict=True)


@pytest.mark.parametrize(
    "build",
    [
        KwargsTwinBuild(KWARGS),
        functools.partial(DigitalTwinSimulator.from_config, DigitalTwinConfig(enabled=True)),
    ],
    ids=["kwargs", "config"],
)
def test_the_provider_pickles_for_a_loader_worker(build) -> None:
    provider = TwinProvider(build, size=(8, 8))
    clone = pickle.loads(pickle.dumps(provider))
    assert clone(_image(12, 8))[0].shape[-2:] == (12, 8)


# ── acquired region: whole acquisitions run, crops are refused, padding is undone ──────

from spectramr.core.acquired_extent import AcquiredRegion  # noqa: E402
from spectramr.infrastructure.physics.degradations.geometry import (  # noqa: E402
    AcquisitionGeometry,
    AcquisitionMode,
)

QUIET = {"enable_motion": False, "enable_b0": False, "enable_b1": False}


@pytest.mark.parametrize(
    ("offset", "size", "input_size"),
    [((-2, 0), (16, 12), (12, 12)), ((4, 4), (8, 8), (10, 10)), ((0, 0), (16, 16), (8, 8))],
    ids=["crop", "window", "smaller"],
)
def test_a_crop_or_window_of_an_acquisition_is_refused(offset, size, input_size) -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS))
    with pytest.raises(ValueError, match="crop or a window"):
        provider(_image(*input_size), acquired=AcquiredRegion(offset, size, input_size))


def test_a_whole_slice_runs_as_without_a_region() -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS))
    _reseed(3)
    got = provider(_image(16, 12), acquired=AcquiredRegion((0, 0), (16, 12), (16, 12)))
    _reseed(3)
    want = provider(_image(16, 12))
    for a, b in zip(got, want, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("mode", [AcquisitionMode.MULTISLICE_2D, AcquisitionMode.VOLUME_3D])
def test_a_stack_or_a_volume_is_accepted_whole(mode) -> None:
    provider = TwinProvider(KwargsTwinBuild(QUIET))
    x = torch.complex(torch.rand(1, 1, 3, 8, 10), torch.zeros(1, 1, 3, 8, 10))
    geometry = AcquisitionGeometry(mode=mode, voxel_mm=None)
    region = AcquiredRegion((0, 0), (8, 10), (8, 10))
    out = provider(x, degradation_only=True, geometry=geometry, acquired=region)
    assert out[0].shape == x.shape


def test_a_padded_slice_runs_at_its_native_size_and_is_padded_back() -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS))
    native = _image(12, 10)
    padded = torch.zeros(2, 1, 16, 12, dtype=native.dtype)
    padded[..., 2:14, 1:11] = native
    _reseed(5)
    got = provider(padded, acquired=AcquiredRegion((2, 1), (12, 10), (16, 12)))
    _reseed(5)
    want = DigitalTwinSimulator(**KWARGS, im_size=(12, 10))(native)
    for g, w in zip(got, want, strict=True):
        assert g.shape[-2:] == (16, 12)
        assert torch.equal(g[..., 2:14, 1:11], w)
        assert not g[..., :2, :].any() and not g[..., 14:, :].any()
    assert tuple(provider.im_size) == (12, 10)
    assert provider.marker_mask.shape[-2:] == (16, 12)
    assert not provider.marker_mask[..., :2, :].any()


def test_an_undersampling_twin_refuses_a_padded_slice() -> None:
    provider = TwinProvider(KwargsTwinBuild({**KWARGS, "enable_undersampling": True}))
    with pytest.raises(ValueError, match="undersamples"):
        provider(_image(16, 12), acquired=AcquiredRegion((2, 1), (12, 10), (16, 12)))


def test_a_batch_of_samples_at_different_regions_is_refused() -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS))
    regions = (
        AcquiredRegion((0, 0), (16, 12), (16, 12)),
        AcquiredRegion((2, 1), (12, 10), (16, 12)),
    )
    with pytest.raises(ValueError, match="mixes acquisitions"):
        provider(_image(16, 12), acquired=regions)


# ── post-twin crop: one window for every output, the grid reads and the caller ──────────


def test_a_post_twin_crop_cuts_every_output_and_read_at_one_window() -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS))
    _reseed(7)
    full = provider(_image(16, 12))
    mask_full = provider.marker_mask
    _reseed(7)
    x = _image(16, 12)
    out = provider(x, crop=(8, 6))
    window = provider._window
    assert window is not None and window.size == (8, 6)
    for f, c in zip(full, out, strict=True):
        assert torch.equal(window.apply(f), c)
    assert torch.equal(provider.marker_mask, window.apply(mask_full))
    assert torch.equal(provider.crop_like(x), window.apply(x))


def test_a_crop_as_large_as_the_slice_is_no_crop() -> None:
    provider = TwinProvider(KwargsTwinBuild(KWARGS))
    out = provider(_image(16, 12), crop=(16, 12))
    assert out[0].shape[-2:] == (16, 12) and provider._window is None


def test_a_post_twin_crop_of_an_undersampling_twin_is_refused() -> None:
    undersampling = {
        **KWARGS,
        "enable_undersampling": True,
        "mask_axis": "phase",
        "phase_encode_axis": -1,
    }
    provider = TwinProvider(KwargsTwinBuild(undersampling))
    with pytest.raises(ValueError, match="undersampling twin"):
        provider(_image(16, 12), crop=(8, 6))
