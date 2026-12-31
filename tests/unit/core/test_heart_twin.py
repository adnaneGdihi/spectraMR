"""The class table of a cine and the instants of its beat."""

import numpy as np
import torch

from spectramr.core.heart_twin import CAVITY, CLASSES, instants, pixel_classes


def test_an_infarct_of_papillary_muscle_stays_in_the_cavity():
    cavity = torch.tensor([True, True, False, False, False])[None, None]
    wall = torch.tensor([False, False, True, True, False])[None, None]
    infarct = torch.tensor([False, True, False, True, False])[None, None]
    found = pixel_classes(cavity, wall, infarct, 1)[0, 0]
    names = ["cavity", "papillary_infarct", "wall", "wall_infarct", "background"]
    assert [CLASSES[i] for i in found.tolist()] == names
    assert torch.equal(torch.isin(found, torch.tensor(CAVITY)), cavity[0, 0])


def test_a_pixel_is_what_most_of_it_is_and_an_infarct_does_not_move_the_outline():
    # Two pixels of 2 x 2 cells: 2 cells of wall with 1 infarcted, 1 of cavity; and 3 of cavity, 1 of wall.
    wall = torch.tensor([[[1, 1, 1, 0], [0, 0, 0, 0]]]).bool()
    cavity = torch.tensor([[[0, 0, 0, 1], [1, 0, 1, 1]]]).bool()
    infarct = torch.tensor([[[1, 0, 1, 0], [0, 0, 0, 0]]]).bool()
    found = pixel_classes(cavity, wall, infarct, 2)[0, 0].tolist()
    assert [CLASSES[i] for i in found] == ["wall_infarct", "cavity"]


def test_pixels_cut_in_half_go_either_way():
    wall = torch.zeros(1, 8, 8, dtype=torch.bool)
    wall[:, :, 3:] = True
    found = pixel_classes(~wall, wall, wall & False, 2)[0]
    assert (found[:, 0] == 1).all() and (found[:, 2:] == 2).all()
    assert sorted(found[:, 1].tolist()) == [1, 1, 2, 2]


def test_the_instants_are_the_first_frames_at_rest_and_at_the_peak():
    assert instants(np.array([0.25, 0.0, 0.5, 1.0, 1.0, 0.0])) == (1, 3)
    assert instants(np.array([0.25, 0.0, 0.5])) is None
