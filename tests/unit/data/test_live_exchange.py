"""The session input file and the volume read back."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from spectramr.data.live_exchange import (
    ReadoutOversamplingUnsettledError,
    read_session_volume,
    volume_kspace,
    write_kspace_input,
    write_session_input,
)


def _grid(lines=(0, 2), ny=4, nx=6, kspace=None, recon=None):
    sampled = np.zeros((ny, nx), bool)
    sampled[list(lines)] = True
    if kspace is None:
        kspace = (np.arange(2 * ny * nx).reshape(2, ny, nx) * sampled).astype(np.complex64)
    return SimpleNamespace(kspace=kspace, sampled=sampled, recon_matrix=recon or (ny, nx))


def _written(tmp_path, grid, axis, oversampling=None):
    from spectramr_io import load

    path = write_session_input(tmp_path, "T2", [grid, grid], axis, oversampling)
    assert path.name == "9000000000_T201.h5"
    return np.asarray(load(path, key="kspace").array), np.asarray(load(path, key="mask").array)


@pytest.mark.parametrize("axis", ["first", "last"])
def test_input_has_the_readout_on_the_named_axis(tmp_path, axis) -> None:
    kspace, mask = _written(tmp_path, _grid(), axis)
    want = _grid().kspace.swapaxes(-1, -2) if axis == "first" else _grid().kspace
    np.testing.assert_array_equal(kspace[1], want)
    np.testing.assert_array_equal(mask, [1, 0, 1, 0])


def test_remove_gives_the_input_of_a_scan_without_oversampling(tmp_path) -> None:
    def centred(x, f, axis=-1):
        return np.fft.fftshift(
            f(np.fft.ifftshift(x, axes=axis), axis=axis, norm="ortho"), axes=axis
        )

    rng = np.random.default_rng(0)
    image = (rng.standard_normal((2, 4, 6)) + 1j).astype(np.complex64)
    lines = np.array([1, 0, 1, 0])[:, None]
    k = lambda x: (centred(centred(x, np.fft.fft), np.fft.fft, -2) * lines).astype(np.complex64)  # noqa: E731
    wide = np.pad(image, ((0, 0), (0, 0), (3, 3)))  # 2x the readout field of view, object inside
    plain, _ = _written(tmp_path, _grid(kspace=k(image)), "last")
    grid = _grid(nx=12, kspace=k(wide), recon=(4, 6))
    over, _ = _written(tmp_path, grid, "last", "remove")
    np.testing.assert_allclose(over, plain, atol=1e-5)
    assert not over[:, :, [1, 3]].any()  # unsampled lines stay exactly zero
    kept, _ = _written(tmp_path, grid, "last", "keep")
    np.testing.assert_array_equal(kept[0], grid.kspace)
    with pytest.raises(ReadoutOversamplingUnsettledError, match=r"'remove'.*'keep'"):
        write_session_input(tmp_path, "T1", [grid], "last")
    with pytest.raises(ValueError, match="must be one of"):
        write_session_input(tmp_path, "T1", [grid], "last", "crop")


def test_what_cannot_be_served_is_refused(tmp_path) -> None:
    partial = _grid()
    partial.sampled[0, :2] = False
    with pytest.raises(ValueError, match="asymmetric echo"):
        write_session_input(tmp_path, "T1", [partial], "first")
    with pytest.raises(ValueError, match="larger than the encoded"):
        write_session_input(tmp_path, "T1", [_grid(recon=(8, 6))], "first")
    with pytest.raises(ValueError, match="sampled lines"):
        write_session_input(tmp_path, "T1", [_grid(), _grid(lines=(1,))], "first")
    with pytest.raises(ValueError, match="matrix"):
        write_session_input(tmp_path, "T1", [_grid(), _grid(nx=8)], "first")
    with pytest.raises(ValueError, match="readout_axis"):
        write_session_input(tmp_path, "T1", [_grid()], "rows")


@pytest.mark.parametrize(("axis", "axes"), [("first", (2, 1, 0)), ("last", (2, 0, 1))])
def test_volume_is_read_back_as_slice_phase_readout(tmp_path, axis, axes) -> None:
    volume = np.arange(1 * 6 * 4 * 2, dtype=np.float32).reshape(1, 6, 4, 2)
    np.save(tmp_path / "v.npy", volume)
    got = read_session_volume(tmp_path / "v.npy", 2, axis)
    np.testing.assert_array_equal(got, volume[0].transpose(axes))
    with pytest.raises(ValueError, match="one-channel"):
        read_session_volume(tmp_path / "v.npy", 3, axis)


def test_the_input_of_any_scan_keeps_the_slice_order_and_one_set_of_lines(tmp_path) -> None:
    from spectramr_io import load

    grids = [_grid(kspace=(s + 1) * _grid().kspace) for s in range(3)]
    path = write_kspace_input(tmp_path / "scan.h5", grids, "last")
    stored = np.asarray(load(path, key="kspace").array)
    np.testing.assert_array_equal(stored, np.stack([g.kspace for g in grids]))
    with pytest.raises(ValueError, match="differ in their sampled lines"):
        write_kspace_input(tmp_path / "mixed.h5", [_grid((0, 2)), _grid((0, 3))], "last")


def test_the_kspace_of_a_volume_may_differ_in_its_lines_but_not_its_shape() -> None:
    grids = [_grid((0, 2)), _grid((1, 3))]
    got = volume_kspace(grids, "first")
    np.testing.assert_array_equal(got, np.stack([g.kspace.swapaxes(-1, -2) for g in grids]))
    with pytest.raises(ValueError, match="matrix"):
        volume_kspace([_grid(), _grid(nx=8)], "last")
