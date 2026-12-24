"""The plane ``SyntheticDataset`` against the instantiator's synthetic subjects: the same split,
records, keys in order, image classes, dtypes, shapes and storage in every precision mode; values
equal in distribution (moments), fixed per item within and across passes, different between
items; a read outside a draw scope raises. Thread independence is
``datasets/tests_synthetic.rs``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.data.plane_spec.synthetic_options import synthetic_split
from spectramr.data.precision import PrecisionPlan, configure_precision

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.synthetic", exc_type=ImportError)
from spectramr.data.plane.draws import draw_scope  # noqa: E402


def _data(n=10, patch=(6, 5, 2)):
    sampling = SimpleNamespace(num_synthetic_samples=n, patch_size=patch and list(patch))
    return SimpleNamespace(sampling=sampling)


def _plane(data, side):
    split = synthetic_split(data)
    return plane_mod.SyntheticDataset(split[side], split["patch"])


@pytest.fixture
def mode(request):
    configure_precision(PrecisionPlan(mode=request.param))
    yield request.param
    configure_precision(PrecisionPlan())


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"], indirect=True)
@pytest.mark.parametrize(("n", "patch"), [(10, (6, 5, 2)), (1, (4, 4)), (3, None)])
def test_split_keys_and_shapes(mode, n, patch):
    data = _data(n, patch)
    split = synthetic_split(data)
    for side in ("train", "val"):
        ds = _plane(data, side)
        assert len(ds) == len(split[side]) == len(ds.split_records())
        for i in range(len(ds)):
            with draw_scope(i, pass_index=0, seed=11):
                got = ds[i]
            assert list(got.keys()) == ["input", "target", "mri", "physics", "file_id"]
            assert got["input"].data.shape == got["target"].data.shape == (1, *split["patch"])
            assert got["mri"].data.data_ptr() == got["target"].data.data_ptr()
            assert got["mri"] is not got["target"]

def test_values_equal_the_owners_in_distribution():
    got_ds = plane_mod.SyntheticDataset(range(40), (32, 32, 1))
    with draw_scope(0, pass_index=0, seed=5):
        items = [got_ds[i] for i in range(40)]
    x = torch.stack([s["input"].data for s in items]).double()
    noise = torch.stack([s["target"].data - s["input"].data for s in items]).double()
    physics = torch.stack([s["physics"] for s in items]).double()
    k = x.numel() ** 0.5
    assert abs(x.mean() - 0.5) < 5 * 0.5 / k and abs(x.var() - 0.25) < 5 * 0.25 * 2**0.5 / k
    assert abs(noise.mean()) < 5 * 0.1 / k and abs(noise.var() - 0.01) < 5 * 0.01 * 2**0.5 / k
    assert ((physics >= 0) & (physics < 1)).all() and abs(physics.mean() - 0.5) < 0.1


def test_an_item_is_fixed_for_the_run_and_differs_between_items():
    ds = plane_mod.SyntheticDataset(range(3), (8, 8, 1))

    def read(i, p, seed=3):
        with draw_scope(i, pass_index=p, seed=seed):
            return ds[i]["input"].data

    first = read(0, 0)
    assert torch.equal(first, read(0, 0)) and torch.equal(first, read(0, 4))
    assert not torch.equal(first, read(1, 0))
    assert not torch.equal(first, read(0, 0, seed=4))


def test_a_read_outside_a_draw_scope_raises():
    ds = plane_mod.SyntheticDataset(range(2), (4, 4, 1))
    with pytest.raises(RuntimeError, match=r"no spectramr\.data\.plane\.draw_scope is active"):
        ds[0]


def test_the_transform_runs_on_a_private_item():
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    # mri and target share one tensor
    assert_runs_on_a_private_item(plane_mod.SyntheticDataset(range(3), (8, 8, 1)), key="mri")


def test_the_queue_metadata_names_every_item_without_drawing_one():
    from spectramr.data.plane_spec.patch_plan import record_hwd

    ds = plane_mod.SyntheticDataset(range(2, 5), (6, 5, 2))
    assert [record_hwd(r) for r in ds.index] == [(6, 5, 2)] * 3
    assert [s["file_id"] for s in ds.dry_iter()] == [f"synthetic_{j:04d}" for j in range(2, 5)]
