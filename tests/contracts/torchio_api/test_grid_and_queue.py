"""Grid tiling and aggregation, the patch Queue and the batch layout the loader hands the model."""

import math

import pytest
import torch
from torch.utils.data import DataLoader

from tests.contracts.torchio_api._helpers import noise_subject


def aggregate(tio, mode, subject, batch_size=4):
    sampler = tio.GridSampler(subject, patch_size=(4, 4, 4), patch_overlap=(2, 2, 2))
    agg = tio.GridAggregator(sampler, overlap_mode=mode)
    for batch in DataLoader(sampler, batch_size=batch_size):
        agg.add_batch(batch["t1"][tio.DATA], batch[tio.LOCATION])
    return len(sampler), agg.get_output_tensor()


@pytest.mark.parametrize(("mode", "atol"), [("crop", 0.0), ("average", 1e-6), ("hann", 1e-6)])
def test_grid_round_trip_reassembles_the_volume(tio, mode, atol):
    s = noise_subject(tio, 0)
    n, out = aggregate(tio, mode, s)
    assert n == 27 and tuple(out.shape) == (1, 8, 8, 8)  # strides of 2 -> 3 positions per axis
    assert float((out - s["t1"].data).abs().max()) <= atol


def test_grid_rejects_an_odd_patch_overlap(tio):
    with pytest.raises(ValueError, match="even"):
        tio.GridSampler(noise_subject(tio, 0), patch_size=(3, 3, 3), patch_overlap=(1, 1, 1))


def loader(tio, *, max_length=6, spv=2, n=3, shuffle=False, batch_size=1):
    ds = tio.SubjectsDataset([noise_subject(tio, i) for i in range(n)])
    queue = tio.Queue(
        ds,
        max_length=max_length,
        samples_per_volume=spv,
        sampler=tio.UniformSampler((4, 4, 4)),
        num_workers=0,
        shuffle_subjects=shuffle,
        shuffle_patches=shuffle,
    )
    return queue, tio.SubjectsLoader(queue, batch_size=batch_size, num_workers=0)


def names(ld):
    return [b["name"][0] for b in ld]


def test_queue_epoch_is_subject_grouped_and_repeats_without_shuffling(tio):
    queue, ld = loader(tio)
    assert queue.iterations_per_epoch == 6 and len(ld) == 6
    first = names(ld)
    assert first == ["s0", "s0", "s1", "s1", "s2", "s2"] and names(ld) == first


def test_queue_smaller_than_an_epoch_still_yields_every_patch(tio):
    queue, ld = loader(tio, max_length=3)
    assert queue.iterations_per_epoch == 6 and names(ld) == ["s0", "s0", "s1", "s1", "s2", "s2"]


def test_queue_shuffling_changes_the_order_but_not_the_multiset(tio):
    torch.manual_seed(0)
    _, ld = loader(tio, shuffle=True)
    a, b = names(ld), names(ld)
    assert sorted(a) == sorted(b) == ["s0", "s0", "s1", "s1", "s2", "s2"] and a != b


def test_loader_length_counts_batches(tio):
    _, ld = loader(tio, batch_size=4)
    assert len(ld) == math.ceil(6 / 4)


def test_batches_carry_image_dicts_with_data_and_a_location_tensor(tio):
    _, ld = loader(tio, batch_size=4)
    first, last = list(ld)
    assert tuple(first["t1"][tio.DATA].shape) == (4, 1, 4, 4, 4)
    assert tuple(last["t1"][tio.DATA].shape) == (2, 1, 4, 4, 4)
    assert tuple(first[tio.LOCATION].shape) == (4, 6) and first["name"][0] == "s0"
    assert {"t1", "seg", "name", tio.LOCATION} <= set(first)


def test_queue_that_cannot_hold_one_volumes_patches_is_rejected(tio):
    _, ld = loader(tio, max_length=2, spv=4)
    with pytest.raises(ValueError):
        list(ld)
