"""The per-group disk cache of NEX-registration shifts, used when no shift store is declared."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from spectramr.data.m4raw.nex_shift_cache import (
    NexShiftCacheError,
    read_cached_shifts,
    shift_cache_key,
    write_cached_shifts,
)
from spectramr.data.m4raw.nex_shift_store import shift_key, write_shift_groups
from spectramr.data.m4raw_registration import (
    REGISTRATION_SLICES,
    SHIFT_UPSAMPLE,
    registration_window,
)
from spectramr.data.plane.datasets import m4raw as m4raw_mod
from spectramr.infrastructure.physics.fft_ops import fft2c
from tests.utils import h5_fixture as h5fx
from tests.utils.nex_oracle import shift_kspace

_SHIFTS = ((0.0, 0.0), (0.9, -0.6), (-0.7, 1.2))
_ZERO_COLUMNS = 6


def _kspace(slices: int = 6, coils: int = 3, size: int = 32) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    image = torch.rand(slices, coils, size, size, generator=gen) + 1j * torch.rand(
        slices, coils, size, size, generator=gen
    )
    kspace = fft2c(image.to(torch.complex64))
    kspace[..., :_ZERO_COLUMNS] = 0
    return kspace


def _write_group(tmp_path: Path, shifts=_SHIFTS, stem: str = "2022_T1") -> list[Path]:
    kspace = _kspace()
    files = []
    for i, (dy, dx) in enumerate(shifts, start=1):
        path = tmp_path / "raw" / f"{stem}{i:02d}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=shift_kspace(kspace, dy, dx).numpy())
        files.append(path)
    return files


def _dataset(files, **kwargs):
    return m4raw_mod.M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        use_repetitions=True,
        target_mode="phase_aligned_mean",
        nex_registration="translation",
        **kwargs,
    )


@pytest.fixture
def cache_env(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(root))
    return root


def _bits(shifts) -> list[str]:
    return [float(x).hex() for pair in shifts for x in pair]


def test_key_changes_with_registration_parameters_and_files(tmp_path) -> None:
    files = _write_group(tmp_path)
    window = registration_window(6)
    base = shift_cache_key(
        files, window, registration_slices=REGISTRATION_SLICES, upsample=SHIFT_UPSAMPLE
    )
    again = shift_cache_key(
        files, window, registration_slices=REGISTRATION_SLICES, upsample=SHIFT_UPSAMPLE
    )
    assert base == again
    assert (
        shift_cache_key(
            files, window, registration_slices=REGISTRATION_SLICES + 2, upsample=SHIFT_UPSAMPLE
        )
        != base
    )
    assert (
        shift_cache_key(
            files, window, registration_slices=REGISTRATION_SLICES, upsample=SHIFT_UPSAMPLE * 2
        )
        != base
    )
    assert (
        shift_cache_key(
            files,
            registration_window(9),
            registration_slices=REGISTRATION_SLICES,
            upsample=SHIFT_UPSAMPLE,
        )
        != base
    )
    assert (
        shift_cache_key(
            files[::-1], window, registration_slices=REGISTRATION_SLICES, upsample=SHIFT_UPSAMPLE
        )
        != base
    )
    stat = files[1].stat()
    os.utime(files[1], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert (
        shift_cache_key(
            files, window, registration_slices=REGISTRATION_SLICES, upsample=SHIFT_UPSAMPLE
        )
        != base
    )


def test_key_changes_with_the_estimator_version(tmp_path, monkeypatch) -> None:
    from spectramr.data.m4raw import nex_shift_cache as cache_mod

    files = _write_group(tmp_path)
    window = registration_window(6)
    kwargs = {"registration_slices": REGISTRATION_SLICES, "upsample": SHIFT_UPSAMPLE}
    base = shift_cache_key(files, window, **kwargs)
    monkeypatch.setattr(cache_mod, "SHIFT_ESTIMATOR_VERSION", cache_mod.SHIFT_ESTIMATOR_VERSION + 1)
    assert shift_cache_key(files, window, **kwargs) != base


def test_a_file_that_does_not_hold_its_key_raises(tmp_path) -> None:
    write_cached_shifts(tmp_path, "a" * 64, _SHIFTS)
    other = tmp_path / "m4raw_nex_shifts" / ("b" * 64 + ".json")
    (tmp_path / "m4raw_nex_shifts" / ("a" * 64 + ".json")).rename(other)
    with pytest.raises(NexShiftCacheError, match="does not hold the group"):
        read_cached_shifts(tmp_path, "b" * 64, len(_SHIFTS))


def test_a_cache_entry_of_the_wrong_length_raises(tmp_path) -> None:
    write_cached_shifts(tmp_path, "c" * 64, _SHIFTS)
    with pytest.raises(NexShiftCacheError, match="3 shift"):
        read_cached_shifts(tmp_path, "c" * 64, 2)


def test_unregistered_arms_do_not_touch_the_cache(tmp_path, cache_env) -> None:
    files = _write_group(tmp_path)
    m4raw_mod.M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        target_mode="phase_aligned_mean",
    )[0]
    assert not cache_env.exists()


def test_a_declared_store_takes_precedence_and_writes_no_cache(tmp_path, cache_env) -> None:
    files = _write_group(tmp_path)
    store_root = tmp_path / "store"
    write_shift_groups(store_root, {shift_key(files): list(_SHIFTS)})
    subject = _dataset(files, nex_shift_root=store_root)[0]
    assert subject["nex_shift_source"] == "store"
    assert not cache_env.exists()
