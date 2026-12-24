"""``ESPIRiTSensitivityTransform`` against ``data/transforms/espirit_sensitivity.py``: maps to
1e-4 (complex, interleaved and float64 k-space, a partly sampled ACS), the stamps, the cache,
published maps, refusals, pickling and the applied record."""

from __future__ import annotations

import pickle
from typing import TypedDict

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.infrastructure.physics import fft_ops
from tests.unit.data.plane._digest import digest
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.espirit_sensitivity")

C, H, W, D = 4, 24, 20, 2
class _Sizes(TypedDict):
    acs_size: int
    kernel_size: int


KW: _Sizes = {"acs_size": 12, "kernel_size": 4}


def _torch_fft2c(x):
    """``fft2c`` through its torch branch: the recorded owner tapes were made with it, and the host
    kernel differs by ~1e-7, which the bitwise ``input`` entry and the maps (2e-5) would show."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fft_ops, "_host_fft_serves", lambda _x: False)
        return fft_ops.fft2c(x)


def _kspace(dtype=torch.complex64, seed=0, h=H, w=W):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    centres = [(-0.6, -0.6), (-0.6, 0.6), (0.6, -0.6), (0.6, 0.6)]
    maps = torch.stack(
        [
            torch.exp(-((yy - a) ** 2 + (xx - b) ** 2)) * torch.exp(1j * (a * yy + b * xx))
            for a, b in centres
        ]
    )
    maps = maps / maps.abs().pow(2).sum(0).sqrt()
    x = torch.complex(
        torch.rand(D, h, w, generator=g) + 0.5, 0.2 * torch.randn(D, h, w, generator=g)
    )
    k = _torch_fft2c((maps[None] * x[:, None]).to(torch.complex64))  # (D, C, H, W)
    return k.permute(1, 2, 3, 0).contiguous().to(dtype)


def _interleaved(k):
    return torch.view_as_real(k).permute(0, 4, 1, 2, 3).flatten(0, 1).contiguous()


def _run(entries, **kw):
    kw = {**KW, **kw}
    want = owner.ESPIRiTSensitivityTransform(**kw)(build(owner_tio, entries))
    got = P.ESPIRiTSensitivityTransform(**kw)(build(T, entries))
    return want, got


@pytest.mark.parametrize(
    "form", ["complex", "interleaved", "interleaved64", "complex128", "masked"]
)
def test_the_maps_and_stamps_are_the_owners(form):
    k = _kspace(torch.complex128 if form == "complex128" else torch.complex64)
    if form == "masked":
        k[:, :, ::3] = 0
    x = {"interleaved": _interleaved(k), "interleaved64": _interleaved(k).double()}.get(form, k)
    key = "input" if form == "complex" else "kspace"
    entries = {key: ("scalar", x), "file_id": "f0"}
    want, got = _run(entries)
    # The owner estimates in the source's precision; complex64 carries its float32 rounding.
    tol = 1e-4 if form in ("complex128", "interleaved64") else 5e-3
    assert_same(want, got, atol={"sensitivity_complex": tol, "sensitivity": tol})


@pytest.mark.parametrize(
    "kw", [{"acs_size": 20}, {"acs_size": 24}, {"acs_size": 24, "eigen_threshold": 0.8}]
)
def test_the_arms_calibration_sizes_give_the_owners_maps(kw):
    # The arms' ACS squares (default 6x6 kernel) on a grid that holds them, read from `input`.
    entries = {"input": ("scalar", _kspace(torch.complex128, h=32, w=32)), "file_id": "f0"}
    want, got = _run(entries, kernel_size=6, keys=("input",), **kw)
    assert_same(want, got, atol={"sensitivity_complex": 1e-4, "sensitivity": 1e-4})


def test_the_cache_serves_the_same_scan_once():
    entries = {"kspace": ("scalar", _kspace()), "file_id": "f0", "slice_index": 3}
    port = P.ESPIRiTSensitivityTransform(**KW)
    first = port(build(T, entries))
    second = port(build(T, entries))
    assert port.cached_scans == 1
    assert digest([first]) == digest([second])
    train = P.ESPIRiTSensitivityTransform(**KW, loader_chain="TRAIN")
    train(build(T, entries))
    assert train.cached_scans == 0 and train.cache_max_mb == 0.0
    clone = pickle.loads(pickle.dumps(port))
    assert clone.cached_scans == 0 and clone.cache_max_mb == port.cache_max_mb
    assert digest([first]) == digest([clone(build(T, entries))])


@pytest.mark.parametrize("tag", ["acs_size=12;kernel_size=4;eigen_threshold=0.95", "acs_size=24"])
@pytest.mark.parametrize("coils", [C, C - 1])
def test_published_maps_are_checked_as_the_owner(tag, coils):
    entries = {
        "kspace": ("scalar", _kspace()),
        "sensitivity_complex": ("scalar", torch.ones(coils, H, W, D, dtype=torch.complex64)),
        "coil_maps_source": "store",
        "coil_maps_calibration": tag,
    }
    outcome = []
    for mod, tio in ((owner, owner_tio), (P, T)):
        try:
            outcome.append(mod.ESPIRiTSensitivityTransform(**KW)(build(tio, entries)))
        except ValueError as e:
            outcome.append(str(e))
    if isinstance(outcome[0], str):
        assert outcome[0] == outcome[1]
    else:
        assert_same(*outcome)


def _raises_alike(entries, **kw):
    kw = {**KW, **kw}
    with pytest.raises(Exception) as w:
        owner.ESPIRiTSensitivityTransform(**kw)(build(owner_tio, entries))
    with pytest.raises(type(w.value)) as g:
        P.ESPIRiTSensitivityTransform(**kw)(build(T, entries))
    assert str(w.value) == str(g.value)


def test_refusals_are_the_owners():
    _raises_alike({"target": ("scalar", torch.rand(1, H, W, D)), "name": "s"})
    _raises_alike({"kspace": ("scalar", _kspace())}, acs_size=3)
    _raises_alike({"kspace": ("scalar", _kspace())}, acs_size=6)
    _raises_alike({"kspace": ("scalar", torch.randn(3, H, W, D))})
    entries = {"target": ("scalar", torch.rand(1, H, W, D))}
    assert_same(*_run(entries, strict=False))
    for kw in (
        {"loader_chain": "TEST"},
        {"cache_max_mb": -1},
        {"loader_chain": "TRAIN", "cache_max_mb": 8},
    ):
        with pytest.raises(ValueError) as w:
            owner.ESPIRiTSensitivityTransform(**kw)
        with pytest.raises(ValueError) as g:
            P.ESPIRiTSensitivityTransform(**kw)
        assert str(w.value) == str(g.value)


def test_a_cache_that_is_no_core_handle_is_refused_by_option_name():
    port = P.ESPIRiTSensitivityTransform(**KW)
    port._native_cache = object()
    with pytest.raises(TypeError, match="option cache: a object is no core handle"):
        port(build(T, {"kspace": ("scalar", _kspace())}))


@pytest.mark.parametrize(
    "keys", [("kspace_raw", "kspace", "input"), ("input", "kspace"), ("kspace",)]
)
def test_the_applied_record_is_the_owners(keys):
    kw = {"keys": keys, "cache_max_mb": 4, "loader_chain": "VAL"}
    assert (
        P.ESPIRiTSensitivityTransform(**kw).applied_record()
        == owner.ESPIRiTSensitivityTransform(**kw).applied_record()
    )


@pytest.mark.parametrize("masked", [False, True])
def test_complex64_maps_are_the_owners_complex128_maps(masked):
    # The owner's complex64 estimate is 3e-3 off its own complex128 one; the plane's is not.
    k = _kspace()
    if masked:
        k[:, :, ::3] = 0
    ref = owner.ESPIRiTSensitivityTransform(**KW)(
        build(owner_tio, {"kspace": ("scalar", k.to(torch.complex128))})
    )["sensitivity_complex"].data
    got = P.ESPIRiTSensitivityTransform(**KW)(build(T, {"kspace": ("scalar", k)}))
    assert (got["sensitivity_complex"].data.to(torch.complex128) - ref).abs().max() < 1e-6


# The cache cases of the owner's ``TestMapsAreEstimatedOncePerScan``: one 4 x 64 x 64 complex64
# map is 128 KiB, so a 0.2 MiB budget admits one scan and keeps it.
def _scan(file_id, scale=1.0):
    k = (_kspace(h=64, w=64)[..., :1] * scale).contiguous()
    return build(T, {"kspace": ("scalar", k), "file_id": file_id, "slice_index": 0})


def _maps(out):
    return out["sensitivity_complex"].data.clone(), out["sensitivity"].data.clone()


def test_a_cache_size_of_zero_disables_it():
    port = P.ESPIRiTSensitivityTransform(acs_size=24, cache_max_mb=0)
    port(_scan("a"))
    port(_scan("a"))
    assert port.cached_scans == 0


def test_the_cache_is_bounded():
    port = P.ESPIRiTSensitivityTransform(acs_size=24, cache_max_mb=0.2)
    port(_scan("a"))
    assert port.cached_scans == 1
    port(_scan("b"))
    port(_scan("a"))
    assert port.cached_scans == 1


def test_cached_maps_are_bit_identical_to_a_fresh_estimate_and_immune_to_a_callers_edit():
    cached = P.ESPIRiTSensitivityTransform(acs_size=24)
    first = cached(_scan("a"))
    reference = P.ESPIRiTSensitivityTransform(acs_size=24, cache_max_mb=0)(_scan("a"))
    first["sensitivity_complex"].data.mul_(0)
    first["sensitivity"].data.mul_(0)
    hit = cached(_scan("a"))
    assert cached.cached_scans == 1
    for key in ("sensitivity_complex", "sensitivity"):
        assert torch.equal(hit[key].data, reference[key].data)


def test_maps_kept_on_disk_serve_the_next_run_and_equal_a_fresh_estimate(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPS_ROOT", str(tmp_path))
    kw = {"acs_size": 24, "loader_chain": "TRAIN", "cache_dir": "$MAPS_ROOT/maps"}
    first = P.ESPIRiTSensitivityTransform(**kw)
    first(_scan("a"))
    again = P.ESPIRiTSensitivityTransform(**kw)
    out = again(_scan("a"))
    assert (first.disk_stats()["writes"], again.disk_stats()["hits"]) == (1, 1)
    assert again.applied_record()["map_cache_dir"] == str(tmp_path / "maps")
    fresh = P.ESPIRiTSensitivityTransform(acs_size=24, cache_max_mb=0)(_scan("a"))
    for a, b in zip(_maps(out), _maps(fresh), strict=True):
        assert torch.equal(a, b)


def test_an_unset_variable_in_cache_dir_is_refused(monkeypatch):
    monkeypatch.delenv("MAPS_ROOT", raising=False)
    with pytest.raises(ValueError, match="MAPS_ROOT"):
        P.ESPIRiTSensitivityTransform(cache_dir="$MAPS_ROOT/maps")


def test_a_failed_disk_write_warns_once_and_training_goes_on(tmp_path):
    port = P.ESPIRiTSensitivityTransform(acs_size=24, cache_max_mb=0, cache_dir=str(tmp_path / "m"))
    (tmp_path / "m").rmdir()
    (tmp_path / "m").write_text("not a directory")
    with pytest.warns(RuntimeWarning, match="keeps no more maps in") as said:
        maps = [_maps(port(_scan("a", s)))[0] for s in (1.0, 2.0)]
    assert len(maps) == 2 and len(said) == 1


def test_unidentified_subjects_with_different_kspace_do_not_collide():
    port = P.ESPIRiTSensitivityTransform(acs_size=24)

    def anonymous(scale):
        k = (_kspace(h=64, w=64)[..., :1] * scale + (1.0 if scale != 1.0 else 0.0)).contiguous()
        return build(T, {"kspace": ("scalar", k)})

    a = _maps(port(anonymous(1.0)))[0]
    b = _maps(port(anonymous(2.0)))[0]
    assert port.cached_scans == 2
    assert not torch.equal(a, b)


def test_a_changed_calibration_window_misses_the_cache():
    port = P.ESPIRiTSensitivityTransform(acs_size=24)
    first = _maps(port(_scan("a")))[0]
    changed = _maps(port(_scan("a", scale=1.5)))[0]
    assert port.cached_scans == 2
    assert not torch.equal(first, changed)


def test_every_slice_is_calibrated_alone_with_its_own_maps():
    k = _kspace()
    batched = P.ESPIRiTSensitivityTransform(**KW)(build(T, {"kspace": ("scalar", k)}))
    maps = batched["sensitivity_complex"].data
    assert maps.shape == (C, H, W, D)
    assert not torch.allclose(maps[..., 0], maps[..., 1], atol=1e-3)
    alone = P.ESPIRiTSensitivityTransform(**KW)(
        build(T, {"kspace": ("scalar", k[..., 1:2].contiguous())})
    )["sensitivity_complex"].data
    assert torch.allclose(maps[..., 1:2], alone, atol=1e-5)


def test_the_subject_carries_the_observed_source_and_acs_sampling():
    k = _kspace()
    out = P.ESPIRiTSensitivityTransform(**KW)(build(T, {"kspace": ("scalar", k)}))
    assert out["espirit_calibration_source"] == "kspace"
    assert float(out["espirit_acs_sampled_fraction"]) == pytest.approx(1.0)
    masked = k.clone()
    masked[:, :, ::2] = 0
    out = P.ESPIRiTSensitivityTransform(**KW, keys=("input",))(
        build(T, {"kspace": ("scalar", k), "input": ("scalar", masked)})
    )
    assert out["espirit_calibration_source"] == "input"
    assert float(out["espirit_acs_sampled_fraction"]) == pytest.approx(0.5)


def test_the_provenance_keys_are_stable():
    from spectramr.data import subject_keys

    assert subject_keys.CALIBRATION_SOURCE_KEY == "espirit_calibration_source"
    assert subject_keys.ACS_SAMPLED_FRACTION_KEY == "espirit_acs_sampled_fraction"
