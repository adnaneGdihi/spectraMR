"""Samples of a played sequence on the image grid. SYNTHETIC signals of an analytic object."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr.data.plane.datasets._scanner_twin_gridding import gridded, is_cartesian, play_of
from spectramr.infrastructure.physics.fft_ops import ifft2c

FOV, N = 224.0, 64


def _signal(k):
    """The signal of a unit Gaussian of 18 mm at (y, x) = (20, -30) mm, ``k`` in cycles/m."""
    kx, ky = torch.from_numpy(k[:, 0]) * 1e-3, torch.from_numpy(k[:, 1]) * 1e-3
    size = torch.exp(-2 * (math.pi * 18) ** 2 * (kx**2 + ky**2))
    return (size * torch.exp(-2j * math.pi * (kx * -30 + ky * 20)))[None].to(torch.complex64)


def _code(k, per):
    k = np.concatenate([k, np.zeros((len(k), 1))], 1) / (FOV * 1e-3)
    return SimpleNamespace(k=k, readout=np.arange(len(k)) // per, readouts=len(k) // per)


def _cartesian():
    ky, kx = np.meshgrid(np.arange(N) - N // 2, np.arange(N) - N // 2, indexing="ij")
    return _code(np.stack([kx.ravel(), ky.ravel()], 1).astype(float), N)


def _radial(spokes=128):
    r = np.arange(-N, N)[None] / 2
    angle = np.pi * np.arange(spokes)[:, None] / spokes
    return _code(np.stack([(r * np.cos(angle)).ravel(), (r * np.sin(angle)).ravel()], 1), 2 * N)


def test_a_radial_scan_grids_to_the_cartesian_one_in_place_and_in_scale():
    straight, radial = _cartesian(), _radial()
    assert is_cartesian(straight, FOV) and not is_cartesian(radial, FOV)
    want, full = gridded(_signal(straight.k), straight, N, N, FOV)
    got, seen = gridded(_signal(radial.k), radial, N, N, FOV)
    assert full.all() and 0.7 < seen.float().mean() < 0.85  # the disc in the square
    a, b = ifft2c(got), ifft2c(want)
    assert (a - b).abs().norm() < 0.03 * b.abs().norm()
    peak = divmod(int(a.abs().argmax()), N)
    assert peak == (N // 2 + round(20 / 3.5), N // 2 + round(-30 / 3.5))


def test_gridding_is_the_weighted_adjoint_and_least_squares_is_nearer_the_object():
    code = _radial()
    want = ifft2c(gridded(_signal(_cartesian().k), _cartesian(), N, N, FOV)[0])
    kept = list(range(0, 128, 4))
    error = {}
    for recon in ("gridding", "least_squares"):
        got, _ = gridded(_signal(code.k), code, N, N, FOV, kept=kept, recon=recon)
        error[recon] = float((ifft2c(got) - want).norm() / want.norm())
    assert error["least_squares"] < 0.01 < error["gridding"] < 0.3


def test_each_coil_is_solved_on_its_own():
    code = _radial()
    one = _signal(code.k)
    both, _ = gridded(torch.cat([one, 2j * one]), code, N, N, FOV, recon="least_squares")
    alone, _ = gridded(one, code, N, N, FOV, recon="least_squares")
    assert (both - torch.cat([alone, 2j * alone])).abs().max() < 1e-4 * alone.abs().max()


def test_kept_lines_and_spokes_are_the_only_ones_measured():
    code = _cartesian()
    kspace, sampled = gridded(_signal(code.k), code, N, N, FOV, kept=[29, 32])
    assert sampled.sum(1).nonzero().flatten().tolist() == [29, 32]
    assert torch.equal(kspace.abs().sum((0, 2)) > 0, sampled.any(1))
    radial = _radial()
    _, half = gridded(_signal(radial.k), radial, N, N, FOV, kept=list(range(0, 128, 8)))
    assert 0 < half.float().mean() < 0.45


def test_a_coarse_scan_fills_the_centre_and_one_beyond_the_grid_is_refused():
    code = _cartesian()
    kspace, _ = gridded(_signal(code.k), code, N, 2 * N, FOV)
    assert kspace.shape == (1, 128, 128) and not kspace[:, :32].any() and kspace[0, 64, 64] != 0
    with pytest.raises(ValueError, match="beyond the k-space"):
        gridded(_signal(_radial().k), _radial(), 32, 32, FOV)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("recon", ["gridding", "least_squares"])
def test_cuda_grids_a_radial_scan_as_the_cpu_does(recon):
    code = _radial()
    host, _ = gridded(_signal(code.k), code, N, N, FOV, recon=recon)
    got, seen = gridded(_signal(code.k).cuda(), code, N, N, FOV, recon=recon)
    assert got.is_cuda and seen.is_cuda
    assert (got.cpu() - host).abs().max() < 1e-4 * host.abs().max()


def test_a_family_scan_plays_the_lines_it_is_given() -> None:
    config = SimpleNamespace(protocols={"t1w": SimpleNamespace(file=None, family="spin_echo")})
    scanner = SimpleNamespace(config=config)
    assert play_of(scanner, "brain", "t1w", "p", 7, [1, 2]) == ("t1w", 7, [1, 2])


@pytest.mark.parametrize(
    ("options", "count"),
    [
        ({"family": "radial"}, 51),
        ({"family": "radial", "half_spokes": True}, 101),
        ({"family": "radial", "spokes": 64, "golden_angle": True}, 64),
        ({"family": "spiral", "interleaves": 8}, 8),
    ],
)
def test_every_acceleration_th_spoke_or_interleave_is_kept(options, count) -> None:
    from tests.unit.data.plane.datasets.test_scanner_twin_play import QUIET, _scanner

    row = {"tr_ms": 100, "te_ms": 6, "flip_deg": 40, **options}
    scanner = _scanner({"p": row}, a=QUIET | {"acceleration": 4})
    assert scanner.encoded("brain", "p", 5.0, 32)[1].readouts == count
    assert play_of(scanner, "brain", "p", "a", 7, [1, 2]) == ("p", 7, list(range(3, count, 4)))


def test_the_density_weights_are_measured_once_per_trajectory_and_kept_lines(monkeypatch):
    from spectramr.data.plane.datasets import _scanner_twin_gridding as gridding

    calls, real = [], gridding.nufft.dcf
    monkeypatch.setattr(gridding.nufft, "dcf", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(gridding, "_READOUTS", gridding._Readouts())
    code = _radial()
    first = gridded(_signal(code.k), code, N, N, FOV)
    again = gridded(_signal(code.k), code, N, N, FOV)
    assert len(calls) == 1 and torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])
    gridded(_signal(code.k), code, N, N, FOV, kept=[0, 8, 16])
    other = _radial(96)
    gridded(_signal(other.k), other, N, N, FOV)
    assert len(calls) == 3 and len(gridding._READOUTS._kept) == 3
    monkeypatch.setattr(gridding, "_LIMIT", 1)  # the newest stays, whatever its size
    gridded(_signal(code.k), code, N, N, FOV, kept=[0, 8])
    assert len(calls) == 4 and len(gridding._READOUTS._kept) == 1


def test_threads_that_need_one_trajectory_measure_it_once_and_a_failure_is_not_kept():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from spectramr.data.plane.datasets import _scanner_twin_gridding as gridding

    kept, code, calls, together = gridding._Readouts(), object(), [], threading.Barrier(4)

    def make():
        calls.append(1)
        threading.Event().wait(0.1)
        if len(calls) == 1:
            raise ValueError("planted")
        return (torch.ones(3),)

    def ask(_):
        together.wait()
        try:
            return kept.of(code, (1,), make)[0].sum().item()
        except ValueError as exc:
            return str(exc)

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(ask, range(4))) == ["planted"] * 4
        assert list(pool.map(ask, range(4))) == [3.0] * 4
    assert len(calls) == 2


def test_the_audit_checks_the_range_without_density_weights(monkeypatch):
    from spectramr.data.plane.datasets import _scanner_twin_gridding as gridding

    monkeypatch.setattr(gridding.nufft, "dcf", lambda *a, **k: pytest.fail("computed weights"))
    code = _radial()
    gridding.require_covered(code, N, FOV)
    with pytest.raises(ValueError, match="beyond the k-space"):
        gridding.require_covered(code, N // 2, FOV)
