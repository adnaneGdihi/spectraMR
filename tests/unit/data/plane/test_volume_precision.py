"""The precision a plane transform computes and returns, as the retired volumes tests pinned it.

``ZNormalization`` and ``Gamma`` return float32 for float64 (spectramr_io#182); the plan-time
refusal for them is covered by ``test_precision_refusal.py``, so they are absent from the
float64 cases here.
"""

import pytest
import torch

import spectramr.data.plane as plane

pytestmark = pytest.mark.unit

FLOAT64 = {
    "RescaleIntensity": lambda: plane.RescaleIntensity((0, 1), percentiles=(1, 99)),
    "RandomAffine": lambda: plane.RandomAffine(scales=0.1, degrees=5),
    "RandomElasticDeformation": lambda: plane.RandomElasticDeformation(max_displacement=1),
    "RandomNoise": lambda: plane.RandomNoise(),
    "RandomBlur": lambda: plane.RandomBlur(),
    "RandomBiasField": lambda: plane.RandomBiasField(),
    "RandomGhosting": lambda: plane.RandomGhosting(),
    "RandomSpike": lambda: plane.RandomSpike(),
}
ALL = {
    **FLOAT64,
    "ZNormalization": lambda: plane.ZNormalization(),
    "RandomGamma": lambda: plane.RandomGamma(),
}


def _run(build, tensor: torch.Tensor) -> torch.Tensor:
    with plane.draw_scope("b2", seed=7):
        return build()(plane.Subject(image=plane.ScalarImage(tensor=tensor)))["image"].data


def _image() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.rand((1, 16, 16, 8), generator=g, dtype=torch.float64)


@pytest.mark.parametrize("name", sorted(FLOAT64))
def test_float64_is_computed_in_float64_not_relabelled(name):
    double = _run(FLOAT64[name], _image())
    single = _run(FLOAT64[name], _image().float())
    assert double.dtype == torch.float64 and single.dtype == torch.float32
    assert not torch.equal(double, single.double())  # a float32 result cast up would be equal


@pytest.mark.parametrize("name", sorted(ALL))
def test_complex_data_raises_instead_of_losing_its_imaginary_part(name):
    image = torch.complex(_image(), _image().flip(1)).to(torch.complex64)
    with pytest.raises((TypeError, NotImplementedError), match=r"real data|complex64"):
        _run(ALL[name], image)
