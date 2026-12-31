"""The classical estimate a session with labelled and contrast-enhanced images is scored against."""

import torch

from spectramr.infrastructure.physics.signal_models.spin_echo_maps import (
    fit_spin_echo_maps,
    spin_echo_signal,
)
from spectramr.infrastructure.training.strategies.multi_param_baseline import (
    classical_fit,
    fit_batch,
)

PROTOCOLS = [(500.0, 15.0, 0.0), (4000.0, 15.0, 0.0), (4000.0, 90.0, 0.0), (4000.0, 90.0, 1000.0)]


def _images():
    one = torch.ones(1, 1, 4, 4)
    return spin_echo_signal(900 * one, 80 * one, one, 8e-4 * one, PROTOCOLS)


def test_label_and_post_contrast_images_stay_out_of_the_fit():
    images = _images()
    extra = torch.cat(
        [images, images[:, 1:2] * 0.99, images[:, 1:2] * 0.95, images[:, :1] * 2], dim=1
    )
    protocols = [*PROTOCOLS, PROTOCOLS[1], PROTOCOLS[1], PROTOCOLS[0]]
    table = [
        {},
        {},
        {},
        {},
        {"asl": ["control"]},
        {"asl": ["label"]},
        {"minutes": torch.tensor([2.0])},
    ]
    got = classical_fit(extra, protocols, table)
    want = fit_spin_echo_maps(extra[:, :5], protocols[:5])
    assert all(torch.equal(got[k], want[k]) for k in want)
    assert torch.allclose(got["perfusion"], images[:, 1:2] * 0.04)


def test_a_plain_session_is_the_plain_fit():
    images = _images()
    got = classical_fit(images, PROTOCOLS, [{}] * 4)
    want = fit_spin_echo_maps(images, PROTOCOLS)
    assert got.keys() == want.keys()


def test_a_session_the_equation_cannot_be_fitted_to_has_no_estimate():
    protocols = [(500.0, 18.4, 0.0), (5500.0, 128.0, 0.0), (7500.0, 98.0, 0.0)]
    assert classical_fit(torch.ones(1, 3, 4, 4), protocols, [{}, {}, {}]) == {}


def test_items_of_other_timing_are_fitted_with_their_own_contrasts():
    images = torch.rand(2, 4, 4, 4, generator=torch.Generator().manual_seed(0)) + 0.1
    present = torch.tensor([[1.0, 1, 1, 1], [1.0, 1, 0, 1]])
    keys = ("TR_ms", "TE_ms", "b_s_per_mm2")
    table = [{k: torch.tensor([v, v]) for k, v in zip(keys, row, strict=True)} for row in PROTOCOLS]
    table[0]["TE_ms"] = table[0]["TE_ms"] + torch.tensor([0.0, 5.0])
    both = fit_batch(images, table, present)
    for b in (0, 1):
        own = [{k: v[b : b + 1] for k, v in row.items()} for row in table]
        one = fit_batch(images[b : b + 1], own, present[b : b + 1])
        assert one and all(torch.equal(one[n][0], both[n][b]) for n in one)
    without = fit_batch(images, table)
    assert any(not torch.equal(both[n][1], without[n][1]) for n in both)
