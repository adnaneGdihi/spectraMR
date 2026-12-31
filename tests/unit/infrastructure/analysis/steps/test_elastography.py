"""Elastography through ``spectramr analyse``: a plane shear wave of known speed."""

import numpy as np
import pytest

from tests.unit.infrastructure.analysis._route import analyse, nifti

F, SPEED, VOXEL = 60.0, 3.0, 1.5
STIFFNESS = 1000.0 * SPEED**2  # Pa


def _phase(shape: tuple[int, int, int], axis: int, amplitude: float) -> np.ndarray:
    """Wave images (X, Y, Z, 8) of a wave of ``SPEED`` that runs along ``axis``."""
    x = np.arange(shape[axis]) * VOXEL * 1e-3
    k = 2 * np.pi * F / SPEED
    offsets = np.arange(8) / 8 * 2 * np.pi
    wave = amplitude * np.cos(offsets - k * x[:, None])
    line = [1, 1, 1, 8]
    line[axis] = shape[axis]
    return np.broadcast_to(wave.reshape(line), (*shape, 8))


@pytest.mark.parametrize("dimensions,shape", [(3, (40, 24, 24)), (2, (40, 40, 2))])
def test_the_stiffness_of_a_plane_wave(tmp_path, dimensions, shape) -> None:
    affine = np.diag([VOXEL, VOXEL, VOXEL, 1.0])
    # A phase of 4 rad wraps.
    phase = np.angle(np.exp(1j * _phase(shape, 0, 4.0)))
    inputs = {"phase": {"kind": "wave_images", "path": nifti(tmp_path, "phase", phase, affine)}}
    steps = [
        {
            "name": "wave_harmonic",
            "reads": {"phase": "phase"},
            "options": {"dimensions": dimensions},
        },
        {
            "name": "invert",
            "reads": {"wave": "wave_harmonic.wave"},
            "options": {"frequency": F, "dimensions": dimensions},
        },
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    stiffness = done.image("invert.storage")
    assert stiffness.shape == shape
    inside = stiffness[np.isfinite(stiffness)]
    assert inside.size and np.median(inside) == pytest.approx(STIFFNESS, rel=0.05)
    assert np.nanmedian(done.image("invert.speed")) == pytest.approx(SPEED, rel=0.03)


def test_highpass_and_curl_keep_the_shear_wave_on_a_smaller_grid(tmp_path) -> None:
    shape, affine = (40, 24, 24), np.diag([VOXEL, VOXEL, VOXEL, 1.0])
    shear, drift = _phase(shape, 0, 1.0), np.zeros((*shape, 8))
    phase = np.stack([drift, shear + 0.5, drift], -1)  # y component, moving along x
    path = nifti(tmp_path, "phase", phase, affine)
    steps = [
        {"name": "wave_harmonic", "reads": {"phase": "phase"}, "options": {"unwrap": False}},
        {"name": "highpass", "reads": {"wave": "wave_harmonic.wave"}, "options": {"cutoff": 0.004}},
        {"name": "curl", "reads": {"wave": "highpass.wave"}},
    ]
    done = analyse(tmp_path, {"phase": {"kind": "wave_images", "path": path}}, steps)
    assert done.code == 0
    turned = done.image("curl.wave")
    assert turned.shape == (36, 20, 20, 3)
    np.testing.assert_allclose(done.affine("curl.wave")[:3, 3], [2 * VOXEL] * 3)
    k = 2 * np.pi * F / SPEED
    middle = np.abs(turned[10:26, 5:15, 5:15])
    assert np.median(middle[..., 2]) == pytest.approx(k, rel=0.1)  # d u_y / dx
    assert middle[..., 0].max() < 0.05 * k


def test_curl_refuses_a_single_component(tmp_path, caplog) -> None:
    path = nifti(tmp_path, "wave", np.ones((8, 8, 8), "complex64"))
    steps = [{"name": "curl", "reads": {"wave": "wave"}}]
    done = analyse(tmp_path, {"wave": {"kind": "wave", "path": path}}, steps)
    assert done.code == 2 and "three components" in caplog.text


@pytest.mark.parametrize("components", [(), (2,)])
def test_the_filter_of_slices_is_that_of_each_slice(components) -> None:
    import torch
    from spectramr_io.elastography import highpass

    from spectramr.data.analysis import Image
    from spectramr.infrastructure.analysis import get_analysis

    entry = get_analysis("highpass")
    real, imaginary = np.random.default_rng(0).standard_normal((2, 12, 10, 3, *components))
    wave = torch.from_numpy(real + 1j * imaginary).to(torch.complex64)
    image = Image(wave, np.diag([2.0, 1.5, 5.0, 1.0]))
    done = entry.run(entry.options(cutoff=0.05, dimensions=2), image)["wave"].data
    assert done.shape == wave.shape
    for z in range(3):
        for c in np.ndindex(*components):
            want = highpass(wave[(..., z, *c)].contiguous(), (2.0, 1.5), 0.05)
            np.testing.assert_allclose(done[(..., z, *c)], want, atol=1e-5)
