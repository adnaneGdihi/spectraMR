"""``DeviceCollate``: with no chain between its halves it is ``ImageCollateStrategy``."""

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.data.plane.collation import ImageCollateStrategy
from spectramr.data.plane.device_batch import DeviceCollate, collate_refusal
from spectramr.data.precision import active_precision


def item(i: int, hw=(6, 5), depth: int = 1, **extra):
    g = torch.Generator().manual_seed(i)
    one = lambda c: plane.ScalarImage(tensor=torch.randn(c, *hw, depth, generator=g))  # noqa: E731
    return plane.Subject(
        kspace=one(4), input=one(2), target=one(2), file_id=f"f{i}", slice_index=i,
        scale=torch.tensor([float(i)]), has_target=True, **extra,
    )  # fmt: skip


def both(items, **options):
    owner = ImageCollateStrategy(**options)
    ours = DeviceCollate(owner.options, active_precision())
    return owner.collate(items), ours.finish(ours(items))


def assert_same(want, got):
    assert list(got) == list(want)
    for key, w in want.items():
        if isinstance(w, torch.Tensor):
            assert torch.equal(got[key], w) and got[key].dtype == w.dtype, key
        else:
            assert got[key] == w, key


@pytest.mark.parametrize("squeeze", [True, False])
@pytest.mark.parametrize("depth", [1, 3])
def test_equal_items_give_the_image_collates_batch(squeeze, depth):
    assert_same(*both([item(i, depth=depth) for i in range(3)], squeeze_depth_dim=squeeze))


@pytest.mark.parametrize("mode", ["zeros", "constant"])
def test_unequal_extents_are_padded_and_recorded_as_the_image_collate_does(mode):
    items = [item(0), item(1), item(2, hw=(9, 8)), item(3, hw=(7, 8))]
    want, got = both(items, squeeze_depth_dim=True, padding_mode=mode, padding_value=2.0)
    assert_same(want, got)
    assert got["input_padding"][2] is None and got["input_padding"][0] is not None


def test_unequal_extents_make_one_part_per_run_and_a_train_batch_refuses_them():
    ours = DeviceCollate(
        ImageCollateStrategy(on_unequal_extent="raise").options, active_precision()
    )
    parts = ours([item(0), item(1), item(2, hw=(9, 8))])
    assert [p["input"]["data"].shape[0] for p in parts] == [2, 1]
    with pytest.raises(ValueError, match="mixes spatial extents"):
        ours.finish(parts)


def test_items_with_different_keys_are_refused():
    ours = DeviceCollate(ImageCollateStrategy().options, active_precision())
    with pytest.raises(ValueError, match="extra"):
        ours([item(0), item(1, extra=1)])


def test_collates_that_cannot_follow_a_chain_are_named():
    options = ImageCollateStrategy().options
    assert collate_refusal("image", options) is None
    assert "slab" in collate_refusal("slab", {})
    assert "reflect" in collate_refusal("image", {**options, "padding_mode": "reflect"})
    assert "variable" in collate_refusal("image", {**options, "allow_variable_shapes": True})


def test_a_stages_flags_come_back_as_the_list_the_image_collate_gives():
    part = {
        "kspace_normalized": torch.tensor([True, False]),
        "has_target": torch.tensor([True] * 2),
    }
    out = DeviceCollate(ImageCollateStrategy().options, active_precision()).finish([part, part])
    assert out["kspace_normalized"] == [True, False, True, False]
    assert torch.is_tensor(out["has_target"]), "a host key stays the tensor the feed keeps"
