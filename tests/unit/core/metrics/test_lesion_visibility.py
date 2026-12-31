"""Contrast-to-noise of a lesion against the tissue around it."""

import pytest
import torch

from spectramr.core.metrics.lesion_visibility import lesion_cnr, lesion_core, unseen


def test_cnr_is_signed_per_contrast_and_ignores_what_is_far_or_outside_the_head():
    lesion = torch.zeros(1, 24, 24)
    lesion[0, 10:14, 10:14] = 1
    head = torch.zeros(1, 24, 24)
    head[0, 2:22, 2:22] = 1
    tissue = torch.where(head > 0, 1.0, 50.0)
    tissue[0, 2:5, 2:5] = 9.0  # six pixels away
    images = torch.cat([tissue + 0.4 * lesion, tissue - 0.2 * lesion, tissue])
    got = lesion_cnr(images, lesion, head, torch.tensor(0.1))
    assert got.tolist() == pytest.approx([4.0, -2.0, 0.0], abs=1e-5)
    assert not lesion_cnr(images, 0 * lesion, head, torch.tensor(0.1)).any()
    assert unseen(torch.tensor([[4.0, 0.0], [-2.0, 1.0], [0.0, -5.0]])).tolist() == [0, 1, 0]


def test_a_lesion_that_fills_no_pixel_keeps_the_contrast_its_partial_pixels_show():
    lesion, head = torch.zeros(1, 24, 24), torch.ones(1, 24, 24)
    lesion[0, 12, 12], lesion[0, 12, 13] = 0.4, 0.1
    got = lesion_cnr(1 + 2.0 * lesion, lesion, head, torch.tensor(0.1))
    assert got.tolist() == pytest.approx([8.0], abs=1e-4)
    assert lesion_core(lesion).sum() == 1 and not lesion_core(0 * lesion).any()
    lesion[0, 12, 13] = 0.6  # one pixel more than half lesion: only such pixels count
    assert torch.equal(lesion_core(lesion), (lesion > 0.5).float())
