"""The replay error is 0 for the maps the k-space came from, and grows with a wrong one."""

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.signal_models.contrast_formulas import contrast_signal
from spectramr.infrastructure.training.strategies.multi_param_replay import replay_loss


def test_true_maps_replay_exactly_and_wrong_ones_do_not():
    n, coils = 8, 2
    one = torch.ones(2, 1, n, n)
    maps = {"t1_ms": 900 * one, "t2_ms": 80 * one, "pd": 0.5 * one, "adc": 1e-3 * one}
    params = torch.tensor([[[500.0, 15.0, 0.0, 0.0], [4000.0, 90.0, 0.0, 1000.0]]] * 2)
    request = (("spin_echo", "spin_echo"), params, [0, 1])
    sens = torch.full((2, coils, n, n), coils**-0.5, dtype=torch.complex64)
    image = contrast_signal(maps, request[0], params).to(torch.complex64)
    batch = {
        "contrast_kspace": fft2c(sens[:, None] * image[:, :, None]),
        "contrast_mask": torch.ones(2, 2, n, n),
        "sensitivity_complex": sens,
    }
    assert float(replay_loss(maps, batch, request).max()) < 1e-5
    # Undersampled outside a sampled centre: the phase still comes from the centre alone.
    mask = torch.zeros(2, 2, n, n)
    mask[..., 3:5, :] = 1
    mask[..., 0, :] = 1
    under = {
        **batch,
        "contrast_mask": mask,
        "contrast_kspace": batch["contrast_kspace"] * mask[:, :, None],
    }
    assert float(replay_loss(maps, under, request).max()) < 0.5
    assert float(replay_loss({**maps, "t2_ms": 40 * one}, batch, request).min()) > 0.1


def _one_contrast_session(mask: torch.Tensor):
    n = mask.shape[-1]
    one = torch.ones(1, 1, n, n)
    maps = {"t1_ms": 900 * one, "t2_ms": 80 * one, "pd": 0.5 * one}
    params = torch.tensor([[[500.0, 15.0, 0.0, 0.0]]])
    request = (("spin_echo",), params, [0])
    sens = torch.full((1, 2, n, n), 2**-0.5, dtype=torch.complex64)
    yy, xx = torch.meshgrid(*[torch.linspace(0, 1, n)] * 2, indexing="ij")
    image = contrast_signal(maps, request[0], params) * torch.polar(torch.ones_like(xx), 2 * yy + xx)
    batch = {
        "contrast_kspace": mask[:, :, None] * fft2c(sens[:, None] * image[:, :, None]),
        "contrast_mask": mask,
        "sensitivity_complex": sens,
    }
    return maps, batch, request


def test_the_phase_centre_is_found_along_rows_and_along_columns():
    lines = torch.zeros(8)
    lines[[0, 3, 4, 6]] = 1
    for mask in (lines.reshape(1, 1, 8, 1), lines.reshape(1, 1, 1, 8)):
        maps, batch, request = _one_contrast_session(mask.expand(1, 1, 8, 8).clone())
        assert float(replay_loss(maps, batch, request)) < 0.7


def test_columns_give_the_transpose_of_rows():
    lines = torch.zeros(8)
    lines[[0, 3, 4, 6]] = 1
    rows = _one_contrast_session(lines.reshape(1, 1, 8, 1).expand(1, 1, 8, 8).clone())
    kspace = rows[1]["contrast_kspace"]
    turned = {
        **rows[1],
        "contrast_kspace": kspace.mT,
        "contrast_mask": rows[1]["contrast_mask"].mT,
    }
    torch.testing.assert_close(
        replay_loss(rows[0], turned, rows[2]), replay_loss(rows[0], rows[1], rows[2])
    )


def test_a_free_gain_is_fitted_only_where_the_batch_says_so():
    maps, batch, request = _one_contrast_session(torch.ones(1, 1, 8, 8))
    scaled = {**batch, "contrast_kspace": 3 * batch["contrast_kspace"]}
    assert float(replay_loss(maps, scaled, request)) > 0.6
    assert float(replay_loss(maps, {**scaled, "free_contrast_gain": torch.tensor([True])}, request)) < 1e-5
    assert float(replay_loss(maps, {**scaled, "free_contrast_gain": torch.tensor([False])}, request)) > 0.6
