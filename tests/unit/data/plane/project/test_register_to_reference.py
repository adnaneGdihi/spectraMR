"""``register_to_reference``: it undoes a known shift, on both forms, and refuses what it cannot."""

from typing import Any

import numpy as np
import pytest
import torch

import spectramr.data.plane as plane
from spectramr.data.chain.registry import build_transform
from spectramr.data.plane.project import RegisterToReference
from tests.unit.data.plane.project._head import affine, head

SHIFT = (9.0, -6.0, 3.0)
DEVICES = ["cpu", pytest.param("cuda", marks=[
    pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
])]  # fmt: skip


def _subject(at=SHIFT, **changed):
    images = {
        "input": plane.ScalarImage(tensor=head(at, contrast=0.5)[0], affine=affine()),
        "target": plane.ScalarImage(tensor=head()[0], affine=affine()),
    }
    return plane.Subject(**{**images, **changed})


def _error(image):
    want = head(contrast=0.5)[0]
    return float((image.cpu() - want).abs().mean() / want.abs().mean())


def test_a_shifted_input_is_laid_over_the_target():
    before = _error(_subject()["input"].data)
    out = build_transform("register_to_reference", kind="translation")(_subject())
    assert before > 0.3 and _error(out["input"].data) < 0.06
    np.testing.assert_allclose(out["input"].affine, affine())
    assert torch.equal(out["target"].data, head()[0])


def test_the_header_position_is_used():
    """The same voxels whose header says they lie elsewhere end where the target is."""
    moved = plane.ScalarImage(tensor=head(contrast=0.5)[0], affine=affine(SHIFT))
    out = RegisterToReference(kind="translation")(_subject(input=moved))
    assert _error(out["input"].data) < 0.06
    np.testing.assert_allclose(out["input"].affine, affine())


def test_a_pair_is_fitted_once_and_another_pair_again(monkeypatch):
    step, fits = RegisterToReference(kind="translation"), []
    fit = step._fit
    monkeypatch.setattr(step, "_fit", lambda *a: fits.append(1) or fit(*a))
    first, again = step(_subject())["input"].data, step(_subject())["input"].data
    assert torch.equal(first, again) and len(fits) == 1
    step(_subject((0.0, 6.0, -3.0)))
    moved = plane.ScalarImage(tensor=head(SHIFT, contrast=0.5)[0], affine=affine((3.0, 0.0, 0.0)))
    step(_subject(input=moved))
    assert len(fits) == 3


@pytest.mark.parametrize("device", DEVICES)
def test_the_batched_form_is_the_items_form(device):
    items = [_subject(at) for at in (SHIFT, (0.0, 6.0, -3.0))]
    at = torch.as_tensor(affine()).expand(2, 4, 4)
    batch: dict[str, Any] = {
        k: {"data": torch.stack([s[k].data for s in items]).to(device), "affine": at.to(device),
            "type": [s[k]["type"] for s in items]}
        for k in ("input", "target")
    }  # fmt: skip
    step = RegisterToReference(kind="translation")
    out = step.apply_device_batch(batch, batch)
    alone = torch.stack([step(s)["input"].data for s in items])
    assert out["input"]["data"].device.type == device and out["target"] is batch["target"]
    assert torch.allclose(
        out["input"]["data"].cpu(), alone, atol=0.02 if device == "cuda" else 1e-5
    )


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"kind": "elastic"}, "kind must be one of"),
        ({"metric": "ncc"}, "metric must be one of"),
        ({"interpolation": "sinc"}, "interpolation must be one of"),
        ({"moving": ["target"]}, "other than the reference"),
        ({"moving": []}, "moving names no image"),
    ],
)
def test_an_option_it_does_not_know_is_refused(changed, message):
    with pytest.raises(ValueError, match=message):
        RegisterToReference(**changed)


def test_an_image_it_cannot_place_is_refused():
    x = head()[0]
    for image, message in (
        (plane.ScalarImage(tensor=x), "identity affine"),
        (plane.ScalarImage(tensor=x[..., :2], affine=affine()), "whole volume"),
        (plane.LabelMap(tensor=x, affine=affine()), "label map"),
    ):
        with pytest.raises(ValueError, match=message):
            RegisterToReference()(_subject(input=image))
