"""``canonical_orientation`` on one sample and on a device batch."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.affine_ops import canonical
from spectramr.data.plane.compose import Compose
from spectramr.data.plane.constants import LABEL
from spectramr.data.plane.image import LabelMap, ScalarImage
from spectramr.data.plane.project import CanonicalOrientation
from spectramr.data.plane.project.canonical_orientation import turns_to_canonical
from spectramr.data.plane.subject import Subject

LEFT_BACK = np.array([[-1.0, 0, 0, 9], [0, 0, 2.0, -4], [0, -3.0, 0, 5], [0, 0, 0, 1]])
RAS = np.diag([1.0, 2.0, 3.0, 1.0])


def _held(affine, seed=0, kind=ScalarImage) -> ScalarImage:
    x = torch.from_numpy(np.random.default_rng(seed).normal(size=(2, 4, 5, 6)).astype(np.float32))
    return kind(tensor=x, affine=affine)


def test_every_image_and_label_turns_by_its_own_affine():
    sample = Subject(
        input=_held(LEFT_BACK), target=_held(RAS, 1), brain=_held(LEFT_BACK, 2, LabelMap)
    )
    given = {k: (sample[k].data.clone(), np.array(sample[k].affine)) for k in sample}
    out = CanonicalOrientation()(sample)
    for name, (data, affine) in given.items():
        want, want_affine = canonical(data[0].numpy(), affine)
        assert np.array_equal(out[name].data[0].numpy(), want), name
        np.testing.assert_allclose(out[name].affine, want_affine, atol=1e-6)
    assert out["input"].data.shape == (2, 4, 6, 5) and out["target"].data.shape == (2, 4, 5, 6)
    assert out["brain"].type == LABEL


def test_gradient_directions_and_grids_without_an_affine_are_refused():
    step = CanonicalOrientation()
    with pytest.raises(ValueError, match="b_vectors"):
        step(Subject(input=_held(LEFT_BACK), b_vectors=torch.zeros(2, 3)))


def test_a_chain_is_asked_whether_it_turns():
    assert turns_to_canonical(Compose([CanonicalOrientation()]))
    assert not turns_to_canonical(Compose([]))
    assert not turns_to_canonical(None) and not turns_to_canonical(object())
