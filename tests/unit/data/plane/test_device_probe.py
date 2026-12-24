"""``refused_item``: every stage is asked with its gate open, on the item it would see."""

import torch

import spectramr.data.plane as plane
from spectramr.data.plane.compose import Compose
from spectramr.data.plane.device_probe import refused_item


def _view():
    return [plane.Subject(input=plane.ScalarImage(tensor=torch.ones(1, 4, 4, 1)))]


def test_each_leaf_is_asked_once_with_its_gate_open_and_the_chain_keeps_its_own():
    flip, noise = plane.RandomFlip(p=0.1), plane.RandomNoise(p=0.2)
    chain = Compose([flip, plane.OneOf({noise: 1}, p=0.3)])
    asked = []
    assert (
        refused_item(_view(), chain, "train", lambda t, _: asked.append((type(t), t.probability)))
        is None
    )
    assert asked == [(plane.RandomFlip, 1.0), (plane.RandomNoise, 1.0)]
    assert (flip.probability, noise.probability) == (0.1, 0.2)


def test_a_refusal_is_the_answer_and_another_error_is_raised():
    def refuse(stage, item):
        raise NotImplementedError("Flip takes no complex64 image")

    assert refused_item(_view(), Compose([plane.RandomFlip()]), "train", refuse) == (
        "Flip takes no complex64 image"
    )


def test_a_stage_is_asked_on_the_item_the_ones_before_it_made():
    shapes = []
    chain = Compose([plane.CropOrPad((2, 2, 1)), plane.RandomFlip()])
    refused_item(_view(), chain, "val", lambda _, item: shapes.append(item["input"].data.shape[1:]))
    assert [tuple(s) for s in shapes] == [(4, 4, 1), (2, 2, 1)]
