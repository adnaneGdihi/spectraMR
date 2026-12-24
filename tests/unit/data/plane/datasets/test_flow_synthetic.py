"""The plane ``FlowSyntheticDataset`` against its owner: the same constructor and split records;
per item the owner's keys in order, shapes, dtypes and Python types, and its invariants (the mask
budget, ``input = target * mask``, the plane masks); values equal in distribution (per-key parity
from injected draws is ``datasets/tests_flow.rs``); fixed per item; and the option contract of
the Rust family. The family's only threaded step is ``fft2c``, whose thread independence
``kernels/fft/tests.rs`` pins."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
import torch

from spectramr.config.schemas.flow_synthetic import FlowSyntheticConfigSchema
from spectramr.core.seeding import SeedPlan
from tests.unit.data.plane._frozen_twin import signature_params, twin

owner_mod = twin(__name__, "spectramr.data.datasets.flow_synthetic_dataset")
check_flow_sample = twin(__name__, "spectramr.data.datasets.flow_sample").check_flow_sample

plane_mod = pytest.importorskip(
    "spectramr.data.plane.datasets.flow_synthetic", exc_type=ImportError
)
native = pytest.importorskip("spectramr_io")

BLOCK = FlowSyntheticConfigSchema(
    enabled=True, train_subjects=2, val_subjects=1, grid=(8, 12, 10), frames=3, coils=2
)
PLAN = SeedPlan(master=3)


def _pair(split: str = "train"):
    args = (BLOCK, 1.5, "four_point_reference", split, PLAN)
    return owner_mod.FlowSyntheticDataset(*args), plane_mod.FlowSyntheticDataset(*args)


def test_the_constructor_and_records_are_the_owners():
    assert signature_params(plane_mod.FlowSyntheticDataset, "__init__") == signature_params(
        owner_mod.FlowSyntheticDataset, "__init__"
    )
    owner, ours = _pair()
    assert len(ours) == len(owner) == 16
    assert ours.split_records() == owner.split_records()


@pytest.mark.parametrize("index", [2, 9, 14])
def test_items_have_the_owners_contract(index):
    owner, ours = _pair()
    o, p = owner[index], ours[index]
    assert list(p) == list(o)
    check_flow_sample(p)
    for k, want in o.items():
        got = p[k]
        assert type(got) is type(want), k
        if isinstance(want, torch.Tensor):
            assert got.shape == want.shape and got.dtype == want.dtype, k
        else:
            assert got == want, k
    assert torch.equal(p["input"], p["target"] * p["mask"])
    per_frame = p["mask"].flatten(2).sum(-1)
    assert torch.equal(per_frame, o["mask"].flatten(2).sum(-1))
    for k, at in (("inlet_mask", 2), ("outlet_mask", 6)):
        assert not p[k][1:].any()
        assert bool(p[k].any()) == (index % 8 == at and bool(p["vessel_mask"].any()))
    coil_rss = p["coil_maps"].abs().pow(2).sum(0)
    assert torch.allclose(coil_rss, torch.ones_like(coil_rss), atol=1e-5)


_CRATE_SRC = (
    Path(os.environ.get("SPECTRAMR_IO_DIR", Path(__file__).resolve().parents[6] / "spectramr_io"))
    / "crates/spectramr_io/src"
)


def test_the_docstring_cites_crate_files_that_exist():
    if not _CRATE_SRC.is_dir():
        pytest.skip("the spectramr_io checkout is not beside this tree")
    cited = re.findall(r"``([\w/]+)\.rs``", plane_mod.__doc__)
    assert cited
    for path in cited:
        assert (_CRATE_SRC / f"{path}.rs").is_file(), path


def test_items_are_fixed_and_splits_differ():
    _, train = _pair()
    _, val = _pair("val")
    assert torch.equal(train[3]["target"], _pair()[1][3]["target"])
    assert torch.equal(train[-1]["target"], train[15]["target"])
    assert not torch.equal(train[3]["target"], val[3]["target"])
    assert train[8]["mask"].equal(train[9]["mask"])
    with pytest.raises(IndexError):
        train[16]


def _options(**change):
    base = {
        "grid": [8, 12, 10],
        "voxel_size_mm": [2.0, 2.0, 2.0],
        "frames": 3,
        "coils": 2,
        "vessels": 2,
        "peak_velocity": 1.0,
        "background_order": 1,
        "background_amplitude": 0.3,
        "noise_std": 0.02,
        "acceleration": 6.0,
        "center_fraction": 0.08,
        "sampling_pattern": "kt_vd_gaussian",
        "sampling_sigma": 0.3,
        "venc": 1.5,
        "encoding_scheme": "four_point_reference",
        "split": "train",
    }
    return list({**base, **change}.items())


def test_unknown_or_unsupported_options_raise():
    native.DatasetIndex("flow_synthetic", [], _options())
    with pytest.raises(ValueError, match="train_subjects"):
        native.DatasetIndex("flow_synthetic", [], [*_options(), ("train_subjects", 2)])
    with pytest.raises(ValueError, match="three directions"):
        native.DatasetIndex("flow_synthetic", [], _options(encoding_scheme="two_point"))
    with pytest.raises(ValueError, match="k-t sampling pattern"):
        native.DatasetIndex("flow_synthetic", [], _options(sampling_pattern="x"))
    with pytest.raises(ValueError, match="venc"):
        native.DatasetIndex("flow_synthetic", [], _options(venc="1.5"))


GRID = (16, 24, 20)
CLEAN = FlowSyntheticConfigSchema(
    enabled=True,
    train_subjects=2,
    val_subjects=1,
    grid=GRID,
    voxel_size_mm=(1.0, 1.0, 1.0),
    frames=4,
    coils=2,
    noise_std=0.0,
    background_amplitude=0.0,
    acceleration=3.0,
    center_fraction=0.2,
)


def _clean(split: str = "train"):
    return plane_mod.FlowSyntheticDataset(CLEAN, 1.5, "four_point_reference", split, PLAN)


def test_noise_free_kspace_is_the_coil_weighted_reference():
    from spectramr.infrastructure.physics.fft_ops import ifftnc

    item = _clean()[5]
    coil_images = ifftnc(item["target"], dims=(-2, -1))
    assert torch.allclose(
        coil_images, item["coil_maps"][:, None, None] * item["image_ref"][None], atol=1e-5
    )


def test_decoding_the_reference_images_returns_the_velocity():
    from spectramr.infrastructure.physics.signal_models.flow_encoding import (
        referenced_decode_images,
    )

    item = _clean()[7]
    decoded = referenced_decode_images(
        item["image_ref"], item["venc"], "four_point_reference", dim=0
    )
    signal = item["image_ref"][0].abs() > 0
    assert torch.allclose(decoded[:, signal], item["velocity"][:, signal], atol=1e-4)


def test_a_subject_keeps_one_mask_across_slices_and_the_next_subject_differs():
    train, val = _clean(), _clean("val")
    assert len(train) == 2 * GRID[0] and len(val) == GRID[0]
    assert torch.equal(train[0]["mask"], train[9]["mask"])
    assert not torch.equal(train[0]["mask"], train[GRID[0]]["mask"])
    assert not torch.equal(train[4]["velocity"], val[4]["velocity"])
    assert (train[3]["subject_id"], train[3]["slice_index"], train[3]["n_slices"]) == (
        "train-000",
        3,
        GRID[0],
    )


def test_an_assembled_volume_conserves_mass_through_the_emitted_planes():
    from spectramr.core.metrics.context import MetricContext
    from spectramr.core.metrics.flow_metrics import ConsistencyOfMass

    val = _clean("val")
    items = [val[x] for x in range(GRID[0])]
    velocity = torch.stack([i["velocity"] for i in items], dim=2)[None]
    inlet = torch.stack([i["inlet_mask"] for i in items], dim=1)
    outlet = torch.stack([i["outlet_mask"] for i in items], dim=1)
    assert inlet.sum() > 0 and outlet.sum() > 0
    ctx = MetricContext(
        voxel_size_mm=items[0]["voxel_size_mm"], inlet_mask=inlet, outlet_mask=outlet
    )
    assert ConsistencyOfMass()(velocity, context=ctx).item() < 5.0


def _first_target(plan: SeedPlan) -> torch.Tensor:
    noisy = CLEAN.model_copy(update={"noise_std": 0.1})
    return plane_mod.FlowSyntheticDataset(noisy, 1.5, "four_point_reference", "train", plan)[0][
        "target"
    ]


def test_the_phantom_follows_run_seeds_flow_synthetic_and_not_the_master_seed():
    base = _first_target(SeedPlan(master=1))
    torch.testing.assert_close(base, _first_target(SeedPlan(master=2)))
    pinned = SeedPlan(master=1, overrides=(("flow_synthetic", 5),))
    assert not torch.equal(base, _first_target(pinned))
    torch.testing.assert_close(_first_target(pinned), _first_target(pinned))
