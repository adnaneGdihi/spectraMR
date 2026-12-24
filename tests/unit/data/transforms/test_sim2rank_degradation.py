"""``sim2rank_degradation``: every slice-capable registry axis as one declared transform."""

from __future__ import annotations

from functools import partial
import pickle
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.seeds import RunSeedsSchema
import spectramr.data.plane as tio
from spectramr.data.chain.registry import get_transform
from spectramr.data.plane.project.sim2rank_degradation import Sim2RankDegradationTransform
from spectramr.infrastructure.physics.degradations.native_call import declared_native_axes
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degradations.registry_queries import (
    phase_only_degradations,
    requirement_free_degradations,
    slice_capable_degradations,
)
from spectramr.infrastructure.physics.degradations.spec import Requirement
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError

pytestmark = pytest.mark.usefixtures("plane_draws")

# run_seed=0 draws what an unseeded stage drew.
_Sim2Rank = partial(Sim2RankDegradationTransform, run_seed=0)


_SLICE = set(slice_capable_degradations())
_FREE = set(requirement_free_degradations())
_PHASE_ONLY = set(phase_only_degradations())
PLAIN_IMAGE_AXES = [a for a in DEGRADATION_REGISTRY if a in _SLICE and a in _FREE]
MAGNITUDE_AXES = [a for a in PLAIN_IMAGE_AXES if a not in _PHASE_ONLY]
NO_SLICE_AXES = [a for a in DEGRADATION_REGISTRY if a not in _SLICE]
MULTICOIL_AXES = [a for a, s in DEGRADATION_REGISTRY.items() if Requirement.MULTICOIL in s.requires]
NATIVE_ONLY_AXES = declared_native_axes()
INPUT_AXES = [
    a
    for a, s in DEGRADATION_REGISTRY.items()
    if a in _SLICE and s.requires - {Requirement.MULTICOIL}
]


def _phantom(dtype: torch.dtype = torch.float32, channels: int = 1) -> torch.Tensor:
    """A positive two-disc phantom with texture, TorchIO ``(C, W, H, 1)``."""
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    disc = (((yy - 32) ** 2 + (xx - 32) ** 2) < 400).double()
    inner = (((yy - 25) ** 2 + (xx - 40) ** 2) < 36).double()
    img = 0.2 + disc + 0.5 * inner + 0.1 * torch.sin(xx / 3.0) * disc
    return img[None, :, :, None].expand(channels, -1, -1, -1).contiguous().to(dtype)


def _subject(data: torch.Tensor, file_id: str = "f0", **extra) -> tio.Subject:
    return tio.Subject(input=tio.ScalarImage(tensor=data.clone()), file_id=file_id, **extra)


def _run(axis: str, data: torch.Tensor, theta=0.6, **kw) -> torch.Tensor:
    t = _Sim2Rank(axis=axis, theta=theta, phase_encode_axis=-2, **kw)
    return t(_subject(data))["input"].data


def test_registry_entry_declares_its_effect() -> None:
    entry = get_transform("sim2rank_degradation")
    from spectramr.data.plane import project as plane_project

    assert entry.cls is plane_project.Sim2RankDegradationTransform
    assert entry.randomness == "per_sample_seeded"
    assert entry.modifies == ("input",)


def test_axis_partition_covers_the_registry() -> None:
    covered = set(PLAIN_IMAGE_AXES) | set(NO_SLICE_AXES) | set(MULTICOIL_AXES) | set(INPUT_AXES)
    assert covered == set(DEGRADATION_REGISTRY)


def test_unknown_axis_raises_listing_the_registry() -> None:
    with pytest.raises(KeyError, match="rigid_motion"):
        _run("rigid_motoin", _phantom(), theta=0.5)


@pytest.mark.parametrize("axis", NO_SLICE_AXES)
def test_axis_without_a_slice_kernel_raises(axis: str) -> None:
    with pytest.raises(ValueError, match="no 2-D slice implementation"):
        _run(axis, _phantom(), theta=0.5)


@pytest.mark.parametrize("axis", INPUT_AXES)
def test_axis_needing_an_unsupplied_input_raises(axis: str) -> None:
    with pytest.raises(ValueError, match="requires input"):
        _run(axis, _phantom(), theta=0.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"theta": 1.5},
        {"theta": [0.6, 0.2]},
        {"axis_kwargs": {"seed": 3}},
        {"axis_kwargs": {"voxel_mm": (1.0, 1.0, 1.0)}},
        {"phase_encode_axis": 0},
    ],
)
def test_bad_knobs_raise(kwargs: dict) -> None:
    base = {"axis": "complex_gaussian", "theta": 0.5, "phase_encode_axis": -2}
    with pytest.raises((ValueError, TypeError)):
        _Sim2Rank(**{**base, **kwargs})(_subject(_phantom()))


def test_kspace_input_domain_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="the operations act on image slices"):
        _Sim2Rank(
            axis="complex_gaussian", theta=0.5, phase_encode_axis=-2, input_domain="kspace"
        )


def test_unknown_axis_kwarg_raises() -> None:
    with pytest.raises(TypeError, match="snr_minimum_db"):
        _run("complex_gaussian", _phantom(), theta=0.5, axis_kwargs={"snr_minimum_db": 3})


@pytest.mark.parametrize("axis", MAGNITUDE_AXES)
def test_real_input_keeps_dtype_and_shape_and_is_degraded(axis: str) -> None:
    x = _phantom()
    y = _run(axis, x)
    assert y.dtype == x.dtype and y.shape == x.shape
    assert not torch.equal(y, x)


def test_a_float64_image_is_refused() -> None:
    with pytest.raises(TypeError, match="float64"):
        _run("rician", _phantom(torch.float64))


@pytest.mark.parametrize("axis", PLAIN_IMAGE_AXES)
def test_complex_input_stays_complex_and_is_degraded(axis: str) -> None:
    x = torch.polar(_phantom(torch.float32), torch.full((1, 64, 64, 1), 0.3))
    y = _run(axis, x)
    assert y.dtype == torch.complex64 and y.shape == x.shape
    assert not torch.equal(y, x)


def test_held_half_input_raises_like_working() -> None:
    with pytest.raises(TypeError, match="float16"):
        _run("rician", _phantom(torch.float16))


@pytest.mark.parametrize("axis", MULTICOIL_AXES)
def test_multicoil_axis_runs_on_complex_coils(axis: str) -> None:
    coils = torch.polar(_phantom(torch.float32, channels=4), torch.full((4, 64, 64, 1), 0.2))
    y = _run(axis, coils)
    assert y.dtype == coils.dtype and y.shape == coils.shape and not torch.equal(y, coils)


def test_signed_real_input_raises() -> None:
    with pytest.raises(ValueError, match="negative values"):
        _run("rician", _phantom() - 1.0)




def test_per_sample_without_file_id_raises() -> None:
    t = _Sim2Rank(axis="rician", theta=0.5, phase_encode_axis=-2)
    with pytest.raises(ValueError, match="file_id"):
        t(tio.Subject(input=tio.ScalarImage(tensor=_phantom())))


def test_pickle_round_trip() -> None:
    t = _Sim2Rank(axis="spike", theta=0.5, phase_encode_axis=-1)
    clone = pickle.loads(pickle.dumps(t))
    assert torch.equal(
        clone(_subject(_phantom()))["input"].data, t(_subject(_phantom()))["input"].data
    )


def _settings(kwargs: dict, *, acquisition: bool = True) -> SimpleNamespace:
    from spectramr.config.schemas.data import TransformSpecSchema
    from spectramr.config.schemas.data_acquisition import DataAcquisitionSchema
    from tests.utils.data_config_stub import DataConfigStub

    data = DataConfigStub(
        transforms=[TransformSpecSchema(name="sim2rank_degradation", kwargs=kwargs)],
        patch_size=(64, 64),
    )
    data.acquisition = (
        DataAcquisitionSchema(phase_encode_axis=-1, acquired_pe_lines="measured")
        if acquisition
        else None
    )
    return SimpleNamespace(
        data=data, run=SimpleNamespace(seed=7, seeds=RunSeedsSchema()), undersampling=None, physics=None, mrf=None
    )


@pytest.mark.parametrize("role", ["train", "val"])
def test_declared_transform_fires_through_the_chain_builder(role: str) -> None:
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings
    from spectramr.data.chain.chain_plan import build_transform_chain

    chain = build_transform_chain(
        chain_config_from_settings(_settings({"axis": "rigid_motion", "theta": [0.3, 0.6]})), role
    )
    (built,) = [t for t in chain.transforms if isinstance(t, Sim2RankDegradationTransform)]
    assert built.run_seed == 7 and built.pe_axis == "H"
    x = _phantom()
    out = chain(_subject(x, target=tio.ScalarImage(tensor=x.clone())))
    assert not torch.equal(out["input"].data, x)
    assert torch.equal(out["target"].data, x)


def test_undeclared_phase_encode_axis_raises() -> None:
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings
    from spectramr.data.chain.chain_plan import build_transform_chain

    cfg = chain_config_from_settings(_settings({"axis": "rician", "theta": 0.5}, acquisition=False))
    with pytest.raises(ValueError, match=r"acquisition\.phase_encode_axis"):
        build_transform_chain(cfg, "train")


def test_yaml_restating_the_phase_encode_axis_raises() -> None:
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings
    from spectramr.data.chain.chain_plan import build_transform_chain

    kwargs = {"axis": "rician", "theta": 0.5, "phase_encode_axis": -1}
    with pytest.raises(ValueError, match="one owner"):
        build_transform_chain(chain_config_from_settings(_settings(kwargs)), "train")


def _zscore_chain(role: str, *, config_only: bool = False):
    from spectramr.config.schemas.data import TransformSpecSchema
    from spectramr.config.schemas.data_acquisition import DataAcquisitionSchema
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings
    from spectramr.data.chain.chain_plan import build_transform_chain
    from tests.utils.data_config_stub import DataConfigStub

    data = DataConfigStub(
        transforms=[
            TransformSpecSchema(
                name="sim2rank_degradation", kwargs={"axis": "rician", "theta": 0.5}
            )
        ],
        patch_size=(64, 64),
        normalize_images=True,
        normalization_type="standard",
    )
    data.acquisition = DataAcquisitionSchema(phase_encode_axis=-1, acquired_pe_lines="measured")
    settings = SimpleNamespace(
        data=data, run=SimpleNamespace(seed=7, seeds=RunSeedsSchema()), undersampling=None, physics=None, mrf=None
    )
    cfg = chain_config_from_settings(settings)
    return cfg if config_only else build_transform_chain(cfg, role)


@pytest.mark.parametrize("role", ["train", "val"])
def test_degradation_runs_before_the_mask_and_the_image_normalization(role: str) -> None:
    from spectramr.data.chain.physics_stage import _build_physics_transform
    from spectramr.data.plane.project.physics_sync import PhysicsSynchronization

    names = [type(t) for t in _zscore_chain(role).transforms]
    mask = type(_build_physics_transform(_zscore_chain(role, config_only=True)))
    degrade = names.index(Sim2RankDegradationTransform)
    order = [degrade, names.index(PhysicsSynchronization), names.index(mask)]
    assert order == sorted(order) and order[-1] < names.index(tio.ZNormalization)


def test_zscore_arm_hands_the_transform_unnormalized_magnitudes() -> None:
    chain = _zscore_chain("train")
    x = _phantom()
    handed = _subject(x, target=tio.ScalarImage(tensor=x.clone()))
    for step in chain.transforms:
        if isinstance(step, Sim2RankDegradationTransform):
            break
        handed = step(handed)
    assert torch.equal(handed["input"].data, x)
    out = chain(_subject(x, target=tio.ScalarImage(tensor=x.clone())))
    assert float(out["input"].data.mean()) == pytest.approx(0.0, abs=1e-4)
