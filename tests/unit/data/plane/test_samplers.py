"""Patch samplers against torchio's: the 36 golden configurations and the draw distributions.

What is drawn is distribution-only (Philox streams, not torch's); everything given the draw is
bitwise: each patch is the crop at its location, the admissible centres are torchio's cleared
probability map, and the label probabilities are torchio's float32 values.
"""

from __future__ import annotations

import pickle
from itertools import product

import numpy as np
import pytest
import torch

from tests.contracts.torchio_api._output_cases import PATCHES, SAMPLERS, SEEDS, VOLUMES
from tests.unit.data.plane._cases import GOLDENS, plane, subject
from tests.unit.data.plane._frozen_twin import twin, twin_run

volumes = twin(__name__, "spectramr.data.volumes")

native = plane._native.native
CASES = list(product(SAMPLERS, VOLUMES, PATCHES, SEEDS))


def _build(tio, name, patch):
    kind = getattr(tio.data, name)
    return kind(patch) if name == "UniformSampler" else kind(patch, "weight")


def _admissible(name, shape, patch, seed):
    """torchio's admissible centres and the plane's, as flat boolean masks."""
    s_owner, s_plane = subject(volumes, shape, seed), subject(plane, shape, seed)
    owner = _build(volumes, name, patch)
    want = owner.process_probability_map(owner.get_probability_map(s_owner), s_owner) > 0
    mine = _build(plane, name, patch)
    cdf = native.plane_weighted_cdf(mine.get_probability_map(s_plane), list(patch), "weight")
    return want.ravel(), np.diff(cdf, prepend=0.0) > 0


@pytest.mark.parametrize(("name", "shape", "patch", "seed"), CASES)
def test_golden_configuration_is_bitwise_given_the_draw(name, shape, patch, seed):
    key = f"sampler:{name}:{'x'.join(map(str, shape))}:{'x'.join(map(str, patch))}:seed{seed}"
    golden_loc, golden_data = GOLDENS[key]
    s = subject(plane, shape, seed)
    with plane.draw_scope("golden", seed=seed):
        patches = list(_build(plane, name, patch)(s, 4))
    loc = torch.stack([p[plane.LOCATION] for p in patches])
    data = torch.stack([p["image"].data for p in patches])
    assert [list(loc.shape), str(loc.dtype)] == [golden_loc["shape"], golden_loc["dtype"]]
    assert [list(data.shape), str(data.dtype)] == [golden_data["shape"], golden_data["dtype"]]
    for p, (i0, j0, k0, i1, j1, k1) in zip(patches, loc.tolist(), strict=True):
        for key_ in ("image", "label", "weight"):
            assert torch.equal(p[key_].data, s[key_].data[:, i0:i1, j0:j1, k0:k1])
        assert (i1 - i0, j1 - j0, k1 - k0) == patch
    if name != "UniformSampler":
        want, mine = _admissible(name, shape, patch, seed)
        assert np.array_equal(want, mine)
        centres = loc[:, :3] + torch.tensor(patch) // 2
        flat = np.ravel_multi_index(centres.T.numpy(), shape[1:])
        assert mine[flat].all()


def _chi_square(counts: np.ndarray, expected: np.ndarray) -> float:
    return float(((counts - expected) ** 2 / expected).sum())


def test_weighted_centres_follow_the_map():
    weights = torch.zeros(1, 6, 6, 6)
    cells = [(1, 1, 1), (2, 3, 4), (4, 4, 2), (3, 1, 3)]
    for value, cell in zip((1.0, 2.0, 3.0, 4.0), cells, strict=True):
        weights[(0, *cell)] = value
    cdf = native.plane_weighted_cdf(weights, [1, 1, 1], "w")
    draws = [tuple(native.plane_sample_cdf(cdf, [6, 6, 6], seed)) for seed in range(20_000)]
    counts = np.array([draws.count(c) for c in cells], dtype=float)
    assert counts.sum() == len(draws)
    # 3 degrees of freedom: P(chi2 > 16.27) = 0.001
    assert _chi_square(counts, np.array([0.1, 0.2, 0.3, 0.4]) * len(draws)) < 16.27


def test_a_weighted_sampler_draws_each_patch_from_its_own_stream():
    s = plane.Subject(t1=plane.ScalarImage(tensor=torch.zeros(1, 6, 6, 6)))
    weights = torch.zeros(1, 6, 6, 6)
    cells = [(1, 1, 1), (2, 3, 4), (4, 4, 2)]
    for value, cell in zip((1.0, 2.0, 5.0), cells, strict=True):
        weights[(0, *cell)] = value
    s.add_image(plane.ScalarImage(tensor=weights), "w")
    with plane.draw_scope("weighted", seed=3):
        patches = list(plane.WeightedSampler(1, "w")(s, 4000))
    centres = [tuple(p[plane.LOCATION][:3].tolist()) for p in patches]
    counts = np.array([centres.count(c) for c in cells], dtype=float)
    assert counts.sum() == len(centres)
    # 2 degrees of freedom: P(chi2 > 13.82) = 0.001
    assert _chi_square(counts, np.array([0.125, 0.25, 0.625]) * len(centres)) < 13.82


def test_uniform_corners_cover_the_valid_range_evenly():
    draws = [tuple(native.plane_patch_corner(seed, [2, 1, 3])) for seed in range(24_000)]
    corners = list(product(range(3), range(2), range(4)))
    counts = np.array([draws.count(c) for c in corners], dtype=float)
    assert counts.sum() == len(draws)
    # 23 degrees of freedom: P(chi2 > 49.73) = 0.001
    assert _chi_square(counts, np.full(len(corners), len(draws) / len(corners))) < 49.73


@pytest.mark.parametrize("channels", [1, 3])
def test_label_probabilities_are_the_owners(channels):
    g = torch.Generator().manual_seed(4)
    if channels == 1:
        label = torch.randint(0, 4, (1, 9, 8, 7), generator=g).float()
        probs = {1: 0.2, 3: 0.5, 2: 0.3}
    else:
        label = (torch.rand(channels, 9, 8, 7, generator=g) > 0.6).float()
        probs = {2: 1.0, 0: 3.0}
    size = np.array((3, 4, 5))
    want = volumes.LabelSampler.get_probabilities_from_label_map(label, probs, size)
    mine = plane.LabelSampler.get_probabilities_from_label_map(label, probs, size)
    assert mine.dtype == want.dtype and torch.equal(mine, want)


def _cleared(sampler, data, size):
    """``data`` with its borders cleared in place by ``sampler``, as a value a tape can hold."""
    out = data.copy()
    sampler.clear_probability_borders(out, size)
    return out


def test_the_numpy_helpers_match_the_owner():
    g = torch.Generator().manual_seed(2)
    data = torch.rand(7, 6, 5, generator=g).double().numpy()
    size = np.array((3, 2, 4), dtype=np.uint16)
    mine = data.copy()
    want = twin_run(_cleared, volumes.WeightedSampler, data, size)
    plane.WeightedSampler.clear_probability_borders(mine, size)
    assert np.array_equal(want, mine)
    cdf_want = volumes.WeightedSampler.get_cumulative_distribution_function(want)
    cdf_mine = plane.WeightedSampler.get_cumulative_distribution_function(mine)
    np.testing.assert_allclose(cdf_mine, cdf_want, rtol=1e-12)
    with plane.draw_scope("helpers", seed=1):
        centre = plane.WeightedSampler.sample_probability_map(mine, cdf_mine)
    assert mine[tuple(centre)] > 0


def test_errors_are_the_owners():
    s = subject(plane)
    s.add_image(plane.ScalarImage(tensor=-torch.ones(1, 24, 20, 16)), "neg")
    with plane.draw_scope("errors", seed=0):
        with pytest.raises(ValueError, match='Negative values found in probability map "neg"'):
            list(plane.WeightedSampler(3, "neg")(s, 1))
        s.add_image(plane.ScalarImage(tensor=torch.zeros(1, 24, 20, 16)), "empty")
        with pytest.raises(RuntimeError, match="Empty probability map"):
            list(plane.WeightedSampler(3, "empty")(s, 1))
        with pytest.raises(RuntimeError, match="cannot be larger"):
            plane.UniformSampler((25, 1, 1))(s, 1)


def test_samplers_pickle():
    for sampler in (plane.UniformSampler(4), plane.LabelSampler(3, "label", {1: 1.0})):
        clone = pickle.loads(pickle.dumps(sampler))
        assert type(clone) is type(sampler) and np.array_equal(clone.patch_size, sampler.patch_size)
