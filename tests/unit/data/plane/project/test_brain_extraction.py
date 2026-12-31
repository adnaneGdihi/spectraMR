"""``brain_extraction``: the mask covers the brain and not the scalp, on both forms."""

from typing import Any

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.data.chain.registry import build_transform
from spectramr.data.plane.project import BrainExtraction
from tests.unit.data.plane.project._head import affine, head
from tests.unit.data.plane.project.test_register_to_reference import DEVICES


def _subject(**changed):
    x, _ = head()
    images = {k: plane.ScalarImage(tensor=x.clone(), affine=affine()) for k in ("input", "target")}
    return plane.Subject(**{**images, **changed})


def _dice(mask):
    brain = head()[1]
    mask = mask.cpu() > 0
    return float(2 * (mask & brain).sum() / (mask.sum() + brain.sum()))


def test_the_mask_is_added_and_nothing_else_changes():
    out = build_transform("brain_extraction")(_subject())
    assert isinstance(out["brain_mask"], plane.LabelMap) and _dice(out["brain_mask"].data) > 0.93
    assert torch.equal(out["input"].data, head()[0])


def test_the_named_images_are_cleared_outside_the_brain():
    out = BrainExtraction(apply_to=["target"])(_subject())
    outside = out["brain_mask"].data == 0
    assert float(out["target"].data[outside].abs().max()) == 0
    assert torch.equal(out["target"].data[~outside], head()[0][~outside])
    assert torch.equal(out["input"].data, head()[0])


@pytest.mark.parametrize("device", DEVICES)
def test_the_batched_form_is_the_items_form(device):
    items, at = [_subject(), _subject()], torch.as_tensor(affine()).expand(2, 4, 4)
    batch: dict[str, Any] = {
        k: {"data": torch.stack([s[k].data for s in items]).to(device), "affine": at.to(device),
            "type": [s[k]["type"] for s in items]}
        for k in ("input", "target")
    }  # fmt: skip
    step = BrainExtraction(apply_to=["input"])
    out = step.apply_device_batch(batch, batch)
    alone = step(items[0])
    assert out["brain_mask"]["data"].device.type == device and out["target"] is batch["target"]
    assert set(out["brain_mask"]["type"]) == {"label"}
    for mask in out["brain_mask"]["data"]:
        both = (mask.cpu() > 0) & (alone["brain_mask"].data > 0)
        assert float(both.sum() / alone["brain_mask"].data.sum()) > 0.99
    assert float(out["input"]["data"][out["brain_mask"]["data"] == 0].abs().max()) == 0
    pair = BrainExtraction(apply_to=["input", "target"]).apply_device_batch(batch, batch)
    for name in batch:
        assert torch.equal(pair[name]["data"], batch[name]["data"] * pair["brain_mask"]["data"])


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"apply_to": "input"}, "list of image names"),
        ({"threshold": 1.0}, "threshold must be"),
        ({"height_mm": 0}, "height_mm must be"),
        ({"iterations": 0}, "iterations must be"),
        ({"iterations": 2.5}, "iterations must be"),
        ({"smoothness": 0}, "smoothness must be"),
    ],
)
def test_an_option_out_of_range_is_refused(changed, message):
    with pytest.raises(ValueError, match=message):
        BrainExtraction(**changed)


def test_an_image_it_cannot_read_or_mask_is_refused():
    x = head()[0]
    with pytest.raises(ValueError, match="identity affine"):
        BrainExtraction()(_subject(input=plane.ScalarImage(tensor=x)))
    elsewhere = plane.ScalarImage(tensor=x, affine=affine((5.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="not on the grid"):
        BrainExtraction(apply_to=["target"])(_subject(target=elsewhere))
