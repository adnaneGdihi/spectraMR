"""Unit tests for spectramr.data.nex_averaging.

Each synthetic repetition carries its own global receiver phase, as M4Raw's do. The
average must be the loader's registered ``phase_aligned_mean`` target, which keeps the
signal a plain complex mean cancels and removes the motion between repetitions, and
must land as one parseable file per contrast, stamped as registered.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data.index.m4raw_identity import parse_m4raw_file_id
from spectramr.data.nex_averaging import reduce_reps as _average_reps
from spectramr.data.m4raw_registration import (
    group_shifts,
    registration_window,
)
from spectramr.data.nex_averaging import average_split, group_split
from tests.fixtures import m4raw_phantom as ph
from tests.utils import h5_fixture as h5fx
from tests.utils.nex_oracle import shift_kspace

SUBJECT = "2022000001"


def _rep(path: Path, phase: float, *, real_storage: bool = False, rss: bool = False) -> Path:
    """One repetition: the phantom's k-space rotated by a global ``phase``, plus a header."""
    data = ph.kspace(ph.phantom(1.0)) * np.exp(1j * phase).astype(np.complex64)
    if real_storage:
        data = np.stack([data.real, data.imag], axis=-1).astype(np.float32)
    with h5fx.File(path, "w") as f:
        f["kspace"] = data
        f["ismrmrd_header"] = ph.header()
        if rss:
            f["reconstruction_rss"] = np.ones((ph.SLICES, ph.SIZE, ph.SIZE), np.float32)
        f.attrs["patient_id"] = SUBJECT
    return path


def _split(src: Path, phases: tuple[float, ...] = (0.0, np.pi), **kw) -> Path:
    src.mkdir(parents=True, exist_ok=True)
    for i, phase in enumerate(phases, start=1):
        _rep(src / f"{SUBJECT}_T2{i:02d}.h5", phase, **kw)
    return src


def _kspace(path: Path) -> torch.Tensor:
    with h5fx.File(path) as f:
        return torch.from_numpy(f["kspace"][()])


def _loader_target(reps: list[torch.Tensor]) -> torch.Tensor:
    """The loader's registered NEX target for ``reps``, on the same slices it estimates from."""
    window = registration_window(reps[0].shape[0])
    shifts = group_shifts([r[window.start : window.stop] for r in reps])
    return _average_reps(reps, "phase_aligned_mean", shifts=shifts)


def test_opposed_receiver_phases_average_to_the_signal_not_to_zero(tmp_path: Path) -> None:
    src = _split(tmp_path / "src")
    average_split(src, tmp_path / "dst", device="cpu")
    averaged = _kspace(tmp_path / "dst" / f"{SUBJECT}_T200.h5")
    reps = [_kspace(p) for p in sorted(src.glob("*.h5"))]
    assert torch.allclose(averaged, reps[0], atol=1e-5)  # aligned onto rep 01's frame
    assert _average_reps(reps, "complex_mean").abs().max() < 1e-5  # what alignment prevents


def test_the_average_is_the_loaders_own_registered_nex_target(tmp_path: Path) -> None:
    src = _split(tmp_path / "src", (0.3, 2.1, -1.2))
    average_split(src, tmp_path / "dst", device="cpu")
    reps = [_kspace(p) for p in sorted(src.glob("*.h5"))]
    torch.testing.assert_close(
        _kspace(tmp_path / "dst" / f"{SUBJECT}_T200.h5"), _loader_target(reps), rtol=1e-5, atol=1e-6
    )


def test_a_repetition_displaced_by_a_pixel_is_registered_before_averaging(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    base = ph.kspace(ph.phantom(1.0))
    moved = shift_kspace(torch.from_numpy(base), 0.0, 1.0).numpy().astype(np.complex64)
    for i, (k, phase) in enumerate(((base, 0.0), (moved, 2.1)), start=1):
        with h5fx.File(src / f"{SUBJECT}_T2{i:02d}.h5", "w") as f:
            f["kspace"] = k * np.exp(1j * phase).astype(np.complex64)
            f["ismrmrd_header"] = ph.header()
    average_split(src, tmp_path / "dst", device="cpu")
    averaged = _kspace(tmp_path / "dst" / f"{SUBJECT}_T200.h5")
    reps = [_kspace(p) for p in sorted(src.glob("*.h5"))]
    torch.testing.assert_close(averaged, _loader_target(reps), rtol=1e-5, atol=1e-6)
    assert not torch.allclose(averaged, _average_reps(reps, "phase_aligned_mean"), atol=1e-3)


def test_the_average_records_the_shifts_it_was_registered_with(tmp_path: Path) -> None:
    src = _split(tmp_path / "src", (0.0, 1.0, 2.0))
    average_split(src, tmp_path / "dst", device="cpu")
    with h5fx.File(tmp_path / "dst" / f"{SUBJECT}_T200.h5") as f:
        assert f.attrs["nex_registration"] == "translation"
        assert f.attrs["nex_registration_shifts"].shape == (3, 2)
        assert f.attrs["nex_registration_anchor"] == f"{SUBJECT}_T201.h5"


def test_a_single_repetition_is_stamped_as_registered_with_zero_shift(tmp_path: Path) -> None:
    src = _split(tmp_path / "src", (0.0,))
    average_split(src, tmp_path / "dst", device="cpu")
    with h5fx.File(tmp_path / "dst" / f"{SUBJECT}_T200.h5") as f:
        assert f.attrs["nex_registration"] == "translation"
        assert np.array_equal(f.attrs["nex_registration_shifts"], np.zeros((1, 2)))


def test_one_file_per_contrast_named_as_an_average_with_its_provenance(tmp_path: Path) -> None:
    src = _split(tmp_path / "src", (0.0, 1.0, 2.0), rss=True)
    _rep(src / f"{SUBJECT}_FLAIR01.h5", 0.0)
    records = average_split(src, tmp_path / "dst", device="cpu")
    assert sorted(p.name for p in (tmp_path / "dst").iterdir()) == [
        f"{SUBJECT}_FLAIR00.h5",
        f"{SUBJECT}_T200.h5",
    ]
    assert [(r["contrast"], len(r["sources"]), r["status"]) for r in records] == [
        ("FLAIR", 1, "averaged"),
        ("T2", 3, "averaged"),
    ]
    assert parse_m4raw_file_id(f"{SUBJECT}_T200").contrast == "T2"
    with h5fx.File(tmp_path / "dst" / f"{SUBJECT}_T200.h5") as f:
        assert f.attrs["nex_average_mode"] == "phase_aligned_mean"
        assert f.attrs["nex_average_count"] == 3
        assert list(f.attrs["nex_average_sources"]) == [f"{SUBJECT}_T20{i}.h5" for i in (1, 2, 3)]
        assert f.attrs["patient_id"] == SUBJECT
        assert f["ismrmrd_header"][()] == ph.header()
        # Reconstructed from rep 01 alone, it would contradict the averaged k-space.
        assert "reconstruction_rss" not in f
        assert list(f.attrs["dropped_kspace_derived_datasets"]) == ["reconstruction_rss"]


def test_real_imag_storage_is_written_back_in_kind(tmp_path: Path) -> None:
    src = _split(tmp_path / "src", real_storage=True)
    average_split(src, tmp_path / "dst", device="cpu")
    with h5fx.File(tmp_path / "dst" / f"{SUBJECT}_T200.h5") as f:
        assert f["kspace"].dtype == np.float32 and f["kspace"].shape[-1] == 2


def test_repetitions_on_different_grids_are_refused_and_not_written(tmp_path: Path) -> None:
    src = _split(tmp_path / "src", (0.0,))
    with h5fx.File(src / f"{SUBJECT}_T202.h5", "w") as f:
        f["kspace"] = ph.kspace(ph.phantom(1.0)[:-2])
        f["ismrmrd_header"] = ph.header()
    (record,) = average_split(src, tmp_path / "dst", device="cpu")
    assert record["status"].startswith("refused: repetitions on different grids")
    assert not (tmp_path / "dst" / f"{SUBJECT}_T200.h5").exists()


@pytest.mark.parametrize(
    ("name", "match"),
    [(f"{SUBJECT}_T200.h5", "already an average"), ("scan.h5", "is not <subject>")],
)
def test_a_file_that_is_not_an_acquired_repetition_stops_the_split(
    tmp_path: Path, name: str, match: str
) -> None:
    src = _split(tmp_path / "src")
    _rep(src / name, 0.0)
    with pytest.raises(ValueError, match=match):
        average_split(src, tmp_path / "dst", device="cpu")
    assert not (tmp_path / "dst").exists()


def test_a_non_empty_destination_is_refused(tmp_path: Path) -> None:
    src = _split(tmp_path / "src")
    (tmp_path / "dst").mkdir()
    (tmp_path / "dst" / "stale.h5").touch()
    with pytest.raises(FileExistsError, match="not empty"):
        average_split(src, tmp_path / "dst", device="cpu")


def test_grouping_reads_names_in_repetition_order_and_writes_nothing(tmp_path: Path) -> None:
    src = _split(tmp_path / "src", (0.0, 1.0, 2.0))
    _rep(src / f"{SUBJECT}_FLAIR01.h5", 0.0)
    before = sorted(src.iterdir())
    groups = group_split(src)
    assert [p.name for p in groups[(SUBJECT, "T2")]] == [f"{SUBJECT}_T20{i}.h5" for i in (1, 2, 3)]
    assert set(groups) == {(SUBJECT, "T2"), (SUBJECT, "FLAIR")}
    assert sorted(src.iterdir()) == before


def _torch_reference(reps: list[torch.Tensor]) -> torch.Tensor:
    """Phase-aligned mean onto rep 0: one dot-product angle per (slice, coil) plane."""
    out = []
    for r in reps:
        dot = (r * reps[0].conj()).sum(dim=(-2, -1), keepdim=True)
        out.append(r * torch.exp(-1j * torch.angle(dot)))
    return torch.stack(out).mean(0)


def _drifted(n: int, dtype: torch.dtype, device: str) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    base = torch.randn(3, 4, 32, 32, generator=g, dtype=dtype)
    noise = [0.01 * torch.randn(base.shape, generator=g, dtype=dtype) for _ in range(n)]
    return [(base * np.exp(1j * 1.1 * i) + noise[i]).to(device) for i in range(n)]


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_the_unregistered_average_matches_an_independent_torch_reference(n, dtype) -> None:
    from spectramr.data.nex_averaging import average_reps

    reps = _drifted(n, dtype, "cpu")
    got = average_reps(reps, registration="none").kspace
    tol = 1e-5 if dtype == torch.complex64 else 1e-12
    torch.testing.assert_close(got, _torch_reference(reps), rtol=tol, atol=tol)


def test_an_empty_group_raises() -> None:
    from spectramr.data.nex_averaging import average_reps

    with pytest.raises(ValueError, match="no repetitions"):
        average_reps([], registration="none")


def test_an_unknown_registration_raises() -> None:
    from spectramr.data.nex_averaging import average_reps

    with pytest.raises(ValueError, match="registration"):
        average_reps(_drifted(2, torch.complex64, "cpu"), registration="rigid")


@pytest.mark.gpu
@pytest.mark.parametrize("registration", ["none", "translation"])
def test_the_cuda_average_matches_the_cpu_average(registration: str) -> None:
    from spectramr.data.nex_averaging import average_reps

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    cpu = average_reps(_drifted(3, torch.complex64, "cpu"), registration=registration)
    cuda = average_reps(_drifted(3, torch.complex64, "cuda"), registration=registration)
    assert cuda.backend != cpu.backend
    torch.testing.assert_close(cuda.kspace.cpu(), cpu.kspace, rtol=1e-4, atol=1e-5)


def _reps(n: int = 3) -> list[torch.Tensor]:
    return [torch.randn(2, 2, 4, 4, dtype=torch.complex64) for _ in range(n)]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda r: _average_reps(r, "bogus"), r'Unknown target_mode: "bogus"'),
        (lambda r: _average_reps(r, "same_repetition"), "is not an average"),
        (lambda r: _average_reps([], "complex_mean"), "received no repetitions to average"),
        (lambda r: _average_reps(r, "complex_mean", exclude_index=3), r"exclude_index 3 is outside the 3"),
        (lambda r: _average_reps(r, "rep_pair"), "needs the input repetition's index"),
        (lambda r: _average_reps(r[:1], "rep_pair", exclude_index=0), "at least one repetition besides"),
        (lambda r: _average_reps(r, "rep_pair", exclude_index=0, pair_position=2), "position 2 is outside the 2"),
        (lambda r: _average_reps(r[:1], "complex_mean", exclude_index=0), "received no repetitions to average"),
        (lambda r: _average_reps(r, "complex_mean", shifts=[(0.0, 0.0)]), r"3 repetitions but shifts of shape \(1, 2\)"),
        (lambda r: _average_reps(r, "complex_mean", shifts=[(0.0, 0.0)] * 2 + [(float("nan"), 0.0)]), "must be finite"),
        (lambda r: _average_reps([x[0, 0] for x in r], "complex_mean"), r"must be \(S, C, H, W\)"),
    ],
)
def test_the_wheel_refuses_a_misused_reduction_with_its_own_message(call, message) -> None:
    """The dataset keeps no second validation: these are spectramr_io.nex's messages."""
    with pytest.raises(ValueError, match=message):
        call(_reps())


def test_a_three_dimensional_group_equals_its_one_slice_volume() -> None:
    reps = _reps()
    flat = _average_reps([r[0] for r in reps], "phase_aligned_mean")
    assert torch.equal(flat, _average_reps([r[:1] for r in reps], "phase_aligned_mean")[0])
