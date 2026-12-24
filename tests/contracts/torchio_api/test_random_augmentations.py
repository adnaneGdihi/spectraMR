"""The nine random augmentations the code base builds, as invariants (observed on torchio 1.2.1)."""

import pytest
import torch

from tests.contracts.torchio_api._helpers import noise_subject

SPATIAL = {"RandomFlip", "RandomAffine", "RandomElasticDeformation"}
NAMES = (
    "RandomFlip",
    "RandomAffine",
    "RandomElasticDeformation",
    "RandomBiasField",
    "RandomGamma",
    "RandomBlur",
    "RandomGhosting",
    "RandomSpike",
    "RandomAnisotropy",
)
# One configuration per transform that visibly changes an 8^3 volume.
ACTIVE = {
    "RandomFlip": {"axes": (0, 1, 2), "flip_probability": 1},
    "RandomAffine": {"degrees": (30, 30, 30)},
    "RandomElasticDeformation": {},
    "RandomBiasField": {"coefficients": 0.5},
    "RandomGamma": {"log_gamma": (0.5, 0.5)},
    "RandomBlur": {"std": 1.5},
    "RandomGhosting": {},
    "RandomSpike": {},
    "RandomAnisotropy": {},
}
IDENTITY = {
    "RandomAffine": {"degrees": 0, "scales": (1, 1), "translation": 0},
    "RandomBiasField": {"coefficients": 0},
    "RandomGamma": {"log_gamma": (0, 0)},
    "RandomBlur": {"std": 0},
}


def _run(tio, name, seed=0, **kw):
    torch.manual_seed(seed)
    return getattr(tio, name)(**kw)(noise_subject(tio, 3))


def _same(a, b):
    return torch.equal(a["t1"].data, b["t1"].data) and torch.equal(a["seg"].data, b["seg"].data)


@pytest.mark.parametrize("name", NAMES)
def test_probability_zero_is_identity(tio, name):
    assert _same(_run(tio, name, p=0), noise_subject(tio, 3))


@pytest.mark.parametrize("name", NAMES)
def test_seeded_runs_repeat_and_change_the_volume(tio, name):
    a, b = _run(tio, name, **ACTIVE[name]), _run(tio, name, **ACTIVE[name])
    assert _same(a, b)
    assert not torch.equal(a["t1"].data, noise_subject(tio, 3)["t1"].data)


@pytest.mark.parametrize("name", NAMES)
def test_shape_dtype_and_label_set_are_preserved(tio, name):
    ref, out = noise_subject(tio, 3), _run(tio, name, **ACTIVE[name])
    for key in ("t1", "seg"):
        assert out[key].data.shape == ref[key].data.shape
        assert out[key].data.dtype == ref[key].data.dtype
    assert set(out["seg"].data.unique().tolist()) <= set(ref["seg"].data.unique().tolist())


@pytest.mark.parametrize("name", sorted(set(NAMES) - SPATIAL))
def test_intensity_transforms_leave_label_maps_alone(tio, name):
    out = _run(tio, name, **ACTIVE[name])
    assert torch.equal(out["seg"].data, noise_subject(tio, 3)["seg"].data)


@pytest.mark.parametrize("name", NAMES)
def test_input_subject_is_not_modified(tio, name):
    subject = noise_subject(tio, 3)
    torch.manual_seed(0)
    getattr(tio, name)(**ACTIVE[name])(subject)
    assert _same(subject, noise_subject(tio, 3))


@pytest.mark.parametrize("name", sorted(IDENTITY))
def test_neutral_parameters_are_identity(tio, name):
    out = _run(tio, name, **IDENTITY[name])
    ref = noise_subject(tio, 3)
    assert torch.allclose(out["t1"].data, ref["t1"].data, atol=1e-5)
    assert torch.equal(out["seg"].data, ref["seg"].data)


@pytest.mark.parametrize("axes", [(0,), (1,), (0, 2), (0, 1, 2)])
def test_flip_with_probability_one_flips_every_chosen_axis(tio, axes):
    out = _run(tio, "RandomFlip", axes=axes, flip_probability=1)
    ref = noise_subject(tio, 3)
    dims = tuple(a + 1 for a in axes)
    assert torch.equal(out["t1"].data, torch.flip(ref["t1"].data, dims))
    assert torch.equal(out["seg"].data, torch.flip(ref["seg"].data, dims))
