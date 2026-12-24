"""The precision plan: what each mode holds data as, and that the readers obey it."""

import numpy as np
import pytest
import torch

from spectramr.data import precision
from spectramr.data.m4raw.reads import _load_kspace
from spectramr.data.precision import PrecisionPlan
from tests.utils import h5_fixture as h5fx

F16, F32, F64 = torch.float16, torch.float32, torch.float64
C64, C128 = torch.complex64, torch.complex128


@pytest.fixture
def plan():
    def use(mode: str) -> PrecisionPlan:
        precision.configure_precision(PrecisionPlan(mode))
        return precision.active_precision()

    yield use
    precision.configure_precision(PrecisionPlan())


@pytest.mark.parametrize(
    ("mode", "stored", "held"),
    [
        ("single", F64, F32), ("single", F16, F32), ("single", C128, C64), ("single", C64, C64),
        ("double", F32, F64), ("double", C64, C128),
        ("half", F64, F16), ("half", C128, C64),
        ("header", F16, F16), ("header", F64, F64), ("header", C128, C128),
        ("single", torch.int16, torch.int16), ("double", torch.bool, torch.bool),
    ],
)  # fmt: skip
def test_target_dtype(mode, stored, held):
    p = PrecisionPlan(mode)
    assert p.target(stored) == held
    assert p.cast(torch.zeros(2, dtype=stored)).dtype == held
    as_numpy = torch.zeros(2, dtype=stored).numpy()
    assert torch.from_numpy(p.cast_array(as_numpy)).dtype == held


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match=r"data\.precision\.mode"):
        PrecisionPlan("quad")


def test_float_dtype_for_integer_sources():
    assert PrecisionPlan("header").float_dtype(torch.int16) == F32
    assert PrecisionPlan("header").float_dtype(F64) == F64
    assert PrecisionPlan("double").float_dtype(torch.int16) == F64


def test_check_names_the_step_that_changed_the_precision():
    p = PrecisionPlan("double")
    p.check(torch.zeros(2, dtype=F64), F32, "batch['input']")
    with pytest.raises(TypeError, match=r"batch\['input'\].*float32"):
        p.check(torch.zeros(2, dtype=F32), F32, "batch['input']")


def test_default_plan_is_single_and_is_stamped():
    assert precision.active_precision() == PrecisionPlan("single")
    assert PrecisionPlan("header").provenance() == {
        "mode": "header", "real": "as stored", "complex": "as stored",
        "compute_real": "torch.float32", "compute_complex": "torch.complex64",
        "chain_entry_cast": None, "complex_held_as": None,
    }  # fmt: skip
    assert PrecisionPlan("half").provenance()["complex_held_as"].startswith("float16 channel pair")


@pytest.mark.parametrize(
    ("stored", "mode", "held"),
    [
        (np.complex128, "single", C64), (np.complex128, "header", C128),
        (np.complex64, "double", C128), (np.complex64, "half", C64),
    ],
)  # fmt: skip
def test_m4raw_kspace_read_follows_the_plan(tmp_path, plan, stored, mode, held):
    path = tmp_path / f"{np.dtype(stored).name}_{mode}.h5"
    data = (np.arange(48).reshape(3, 1, 4, 4) * (1 + 0.5j)).astype(stored)
    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=data)
    plan(mode)
    out = _load_kspace(path, 1)
    assert out.dtype == held
    assert torch.allclose(out.to(C128), torch.from_numpy(data[1:2]).to(C128))


@pytest.mark.parametrize(("mode", "held"), [("single", C64), ("header", C128), ("half", C64)])
def test_m4raw_real_pair_follows_the_plan(tmp_path, plan, mode, held):
    path = tmp_path / f"pair_{mode}.h5"
    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=np.random.default_rng(0).random((2, 4, 4, 2)))
    plan(mode)
    assert _load_kspace(path).dtype == held


@pytest.mark.parametrize(
    ("mode", "stored", "held"),
    [("single", np.float64, F32), ("double", np.float32, F64), ("half", np.float32, F16),
     ("header", np.float64, F64), ("header", np.float16, F16)],
)  # fmt: skip
def test_precision_set_at_read_survives_the_transform_chain(tmp_path, plan, mode, stored, held):
    from spectramr.data import io_strategies
    from spectramr.data import plane as tio
    from spectramr.data.chain.chain_compose import _compose_copying_once

    path = tmp_path / "volume.npy"
    np.save(path, np.random.default_rng(0).random((1, 16, 16, 8)).astype(stored))
    active = plan(mode)
    image = io_strategies._hold_real(torch.from_numpy(np.load(path)))
    assert image.dtype == held
    # The loader chain lifts held float16 at entry and narrows it at exit. Gamma and
    # ZNormalization return float32 for float64 (spectramr_io#182), refused at plan time.
    chain = _compose_copying_once([
        tio.RandomFlip(axes=0), tio.RandomNoise(),
        tio.RandomBlur(), tio.RandomBiasField(),
    ])  # fmt: skip
    with tio.draw_scope("precision", seed=1):
        out = chain(tio.Subject(image=tio.ScalarImage(tensor=image)))["image"].data
    active.check(out, torch.from_numpy(np.empty(0, stored)).dtype, "chain output")


def test_the_config_applies_the_plan(plan):
    from spectramr.config.schemas.data import DataConfigSchema

    cfg = DataConfigSchema(precision={"mode": "double"})
    assert precision.apply_precision(cfg)["real"] == "torch.float64"
    assert precision.active_precision() == PrecisionPlan(
        "double", torch.float64
    )  # data-only: compute = held


@pytest.mark.parametrize(
    ("stored", "mode", "held"),
    [(np.float64, "single", F32), (np.float64, "header", F64), (np.int16, "header", F32),
     (np.int16, "double", F64), (np.float32, "half", F16)],
)  # fmt: skip
def test_nifti_read_infers_precision_from_the_header(tmp_path, plan, stored, mode, held):
    from spectramr.data import io_strategies
    from tests.utils import nifti_fixture as nii

    data = (np.random.default_rng(0).random((6, 6, 4)) * 100).astype(stored)
    path = tmp_path / "v.nii"
    nii.save(nii.Nifti1Image(data, np.eye(4)), path)
    plan(mode)
    out = io_strategies.load_tensor_from_file(path)
    assert out.dtype == held
    if held == F64 and stored == np.float64:
        assert torch.equal(out.reshape(data.shape), torch.from_numpy(data))  # no float32 detour
