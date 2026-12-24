"""Patch samplers: where a patch comes from, and the LOCATION that says so."""

import pytest
import torch

from tests.contracts.torchio_api._helpers import noise_subject


def location(patch, tio):
    return [int(v) for v in patch[tio.LOCATION]]


def test_uniform_patches_lie_inside_the_volume_and_carry_their_location(tio):
    s = noise_subject(tio, 0)
    patches = list(tio.UniformSampler((3, 4, 5))(s, 20))
    assert len(patches) == 20
    for p in patches:
        i0, j0, k0, i1, j1, k1 = location(p, tio)
        assert (i1 - i0, j1 - j0, k1 - k0) == (3, 4, 5)
        assert min(i0, j0, k0) >= 0 and i1 <= 8 and j1 <= 8 and k1 <= 8
        assert tuple(p.spatial_shape) == (3, 4, 5)
        assert torch.equal(p["t1"].data, s["t1"].data[:, i0:i1, j0:j1, k0:k1])  # oracle: a crop


def test_uniform_sampler_covers_every_valid_corner_given_enough_draws(tio):
    torch.manual_seed(0)
    seen = {
        tuple(location(p, tio)[:3])
        for p in tio.UniformSampler((7, 7, 7))(noise_subject(tio, 0), 400)
    }
    assert seen == {(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)}


def test_weighted_sampler_centres_on_a_single_voxel_probability_map(tio):
    s = noise_subject(tio, 0)
    prob = torch.zeros(1, 8, 8, 8)
    prob[0, 4, 4, 4] = 1.0
    s.add_image(tio.ScalarImage(tensor=prob), "prob")
    for p in tio.WeightedSampler((3, 3, 3), "prob")(s, 5):
        assert location(p, tio) == [3, 3, 3, 6, 6, 6]


def test_label_sampler_draws_patches_centred_on_the_requested_label(tio):
    s = noise_subject(tio, 0)
    patches = list(tio.LabelSampler((3, 3, 3), "seg", {1: 1.0})(s, 6))
    assert [float(p["seg"].data[0, 1, 1, 1]) for p in patches] == [1.0] * 6


def test_a_patch_larger_than_the_volume_is_rejected(tio):
    with pytest.raises((ValueError, RuntimeError)):
        list(tio.UniformSampler((9, 9, 9))(noise_subject(tio, 0), 1))
