"""Views of a dataset without its transform chain and without its coil head."""

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.data.plane import draws
from spectramr.data.plane.compose import call_owned
from spectramr.data.plane.dataset_views import with_transform, without_coil_head
from spectramr.data.plane_spec.queue_guards import KeptSubjects
from tests.unit.data.plane._coil_heads import CASES, HAS_DEFER, C, assert_same_item, fastmri, m4raw

pytestmark = pytest.mark.skipif(not HAS_DEFER, reason="spectramr_io without deferred coil heads")


@pytest.mark.parametrize("name", CASES)
def test_the_raw_item_and_the_stage_give_the_datasets_item(name, tmp_path):
    make, options = CASES[name]
    dataset = make(tmp_path, **options)
    raw, head = without_coil_head(dataset)
    assert len(raw) == len(dataset) and getattr(dataset, "coil_head", None) is None
    for i in (0, len(dataset) - 1):
        with draws.draw_scope(i, seed=3, pass_index=1):
            want = dataset[i]
        with draws.draw_scope(i, seed=3, pass_index=1):
            item = raw[i]
            assert any(C in v.shape[:2] or 2 * C in v.shape[:2] for v in item.get_images())
            assert_same_item(call_owned(head, item), want)


@pytest.mark.parametrize("make", [fastmri, m4raw])
def test_a_dataset_that_keeps_its_coils_has_no_head_to_move(make, tmp_path):
    key = "mode" if make is fastmri else "coil_processing_mode"
    assert without_coil_head(make(tmp_path, **{key: "none"})) is None


def test_a_view_that_left_its_head_has_none_to_leave(tmp_path):
    raw, _ = without_coil_head(fastmri(tmp_path))
    with pytest.raises(ValueError, match="already"):
        without_coil_head(raw)


@pytest.mark.parametrize("wrap", [
    lambda d: torch.utils.data.Subset(d, [3, 1]), lambda d: KeptSubjects(d, [3, 1])
])  # fmt: skip
def test_index_wrappers_are_kept_around_both_views(wrap, tmp_path):
    chain = plane.Compose([plane.RandomFlip()])
    dataset = fastmri(tmp_path, chain)
    view = with_transform(wrap(dataset), chain, None)
    raw, head = without_coil_head(view)
    assert dataset.transform is chain and type(raw) is type(view) and len(raw) == 2
    assert_same_item(call_owned(head, raw[0]), fastmri(tmp_path)[3])


def test_a_dataset_that_does_more_after_its_chain_has_no_view(tmp_path):
    class Later(torch.utils.data.Dataset):
        transform = None

    assert with_transform(Later(), None, None) is None
