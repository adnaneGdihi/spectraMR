"""Each reader and dataset load holds what ``data.precision.mode`` plans, and keeps the values."""

import numpy as np
import pytest
import torch

from spectramr.data import io_strategies as io
from spectramr.data import precision
from spectramr.data.precision import PrecisionPlan
from tests.unit.data.test_io_strategies import _write_bart, _write_mrd
from tests.utils import h5_fixture as h5fx
from tests.utils.h5py_oracle import h5py
from tests.utils.scipy_io_oracle import require_scipy_io

F16, F32, F64 = torch.float16, torch.float32, torch.float64
C64, C128 = torch.complex64, torch.complex128
MODES = ("single", "double", "half", "header")


@pytest.fixture
def plan():
    def use(mode: str) -> PrecisionPlan:
        precision.configure_precision(PrecisionPlan(mode))
        return precision.active_precision()

    yield use
    precision.configure_precision(PrecisionPlan())


def _close(out: torch.Tensor, ref: np.ndarray, tol: float = 1e-2) -> None:
    assert torch.allclose(out.to(C128), torch.from_numpy(np.asarray(ref)).to(C128), atol=tol)


def _expect(mode: str, table: tuple) -> torch.dtype:
    return dict(zip(MODES, table, strict=True))[mode]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("stored", "held"),
    [(np.float64, (C64, C128, C64, C128)), (np.float16, (C64, C128, C64, C64))],
)
def test_fastmri_real_pair_kspace_and_rss(tmp_path, plan, mode, stored, held):
    pair = np.random.default_rng(0).random((2, 1, 4, 4, 2)).astype(stored)
    rss = np.random.default_rng(1).random((2, 4, 4))
    path = tmp_path / "f.h5"
    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=pair)
        f.create_dataset("reconstruction_rss", data=rss)
    plan(mode)
    out = io.FastMRIH5Strategy().load(str(path))
    assert out["kspace"].dtype == _expect(mode, held)
    _close(out["kspace"], pair[..., 0] + 1j * pair[..., 1])
    assert out["data"].dtype == _expect(mode, (F32, F64, F16, F64))
    _close(out["data"], rss)


@pytest.mark.parametrize("mode", MODES)
def test_fastmri_torchio_tensor_follows_the_plan(tmp_path, plan, mode):
    path = tmp_path / "f.h5"
    with h5fx.File(path, "w") as f:
        f.create_dataset("reconstruction_rss", data=np.ones((2, 4, 4)))
    plan(mode)
    out = io.FastMRIH5Strategy.load_torchio_tensor(path)
    assert out.dtype == _expect(mode, (F32, F64, F16, F64))


@pytest.mark.parametrize("mode", MODES)
def test_bart_cfl(tmp_path, plan, mode):
    arr = (np.arange(24).reshape(2, 3, 4) * (1 + 0.5j)).astype(np.complex64)
    cfl = _write_bart(tmp_path, "k", arr)
    plan(mode)
    out = io.BartCflStrategy().load(str(cfl))["data"]
    assert out.dtype == _expect(mode, (C64, C128, C64, C64))
    _close(out, arr)


@pytest.mark.parametrize("mode", MODES)
def test_ismrmrd_kspace_and_trajectory(tmp_path, plan, mode):
    path = tmp_path / "s.mrd"
    _write_mrd(path)
    plan(mode)
    out = io.IsmrmrdStrategy().load(str(path))
    assert out["kspace"].dtype == _expect(mode, (C64, C128, C64, C64))
    assert out["trajectory"].dtype == _expect(mode, (F32, F64, F32, F32))


@pytest.mark.differential
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("part", [np.float32, np.float64])
def test_mat_v73_compound_complex_and_plain_arrays(tmp_path, plan, mode, part):
    real = np.random.default_rng(0).random((3, 4)).astype(part)
    compound = np.empty((3, 4), np.dtype([("real", part), ("imag", part)]))
    compound["real"], compound["imag"] = real, 2 * real
    path = tmp_path / "m.mat"
    with h5py.File(path, "w", userblock_size=512) as f:
        f.create_dataset("c", data=compound)
        f.create_dataset("x", data=real)
    with open(path, "r+b") as fh:  # the MATLAB v7.3 signature a real .mat carries
        fh.write(b"MATLAB 7.3 MAT-file, Platform: GLNXA64".ljust(124) + b"\x00\x02IM")
    plan(mode)
    variables = {k: io.MatStrategy().load(str(path), {"mat_key": k})["data"] for k in "cx"}
    header_c = C128 if part == np.float64 else C64
    assert variables["c"].dtype == _expect(mode, (C64, C128, C64, header_c))
    _close(variables["c"], real + 2j * real)
    stored = F64 if part == np.float64 else F32
    assert variables["x"].dtype == _expect(mode, (F32, F64, F16, stored))


@pytest.mark.differential
@pytest.mark.parametrize("mode", MODES)
def test_mat_v5_arrays(tmp_path, plan, mode):
    scipy_io = require_scipy_io()

    path = tmp_path / "m5.mat"
    scipy_io.savemat(path, {"c": np.ones((2, 2)) + 1j, "x": np.ones((2, 2))})
    plan(mode)
    variables = {k: io.MatStrategy().load(str(path), {"mat_key": k})["data"] for k in "cx"}
    assert variables["c"].dtype == _expect(mode, (C64, C128, C64, C128))
    assert variables["x"].dtype == _expect(mode, (F32, F64, F16, F64))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("data", "held"),
    [
        (np.random.default_rng(0).random((2, 4, 4, 2)).astype(np.float16), (C64, C128, C64, C64)),
        ((np.ones((2, 4, 4)) * (1 + 2j)).astype(np.complex128), (C64, C128, C64, C128)),
    ],
)
def test_kspace_volume_stack(tmp_path, plan, mode, data, held):
    from spectramr.data.kspace_volume_stack import load_kspace_from_h5

    path = tmp_path / "k.h5"
    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=data)
    plan(mode)
    out = load_kspace_from_h5(path)
    assert out.dtype == _expect(mode, held)
    _close(out, data[..., 0] + 1j * data[..., 1] if data.dtype.kind == "f" else data)


@pytest.mark.parametrize("mode", MODES)
def test_synthetic_pde_samples_are_generated_in_the_plan(plan, mode):
    from spectramr.data.plane.datasets.burgers import BurgersDataset
    from spectramr.data.plane.datasets.darcy import DarcyDataset

    plan(mode)
    held = _expect(mode, (F32, F64, F16, F32))
    seeds = {"run_seed": 0, "split": "train"}
    for sample in (
        BurgersDataset(resolution=32, **seeds)[0],
        DarcyDataset(resolution=16, **seeds)[0],
    ):
        assert {sample[k].data.dtype for k in ("input", "target")} == {held}
