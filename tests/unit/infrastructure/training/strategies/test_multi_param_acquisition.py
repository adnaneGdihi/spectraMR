import math
import types

import pytest
import torch

from spectramr.infrastructure.training.strategies.multi_param_acquisition import (
    check_network,
    draw_present,
    likelihood_error,
    map_std,
    read_acquisition,
)


@pytest.mark.parametrize("kind", ["gaussian", "laplace"])
def test_likelihood_error_is_the_closed_form_weighted_mean(kind):
    value, target = torch.tensor([[[[2000.0, 500.0]]]]), torch.tensor([[[[1000.0, 1000.0]]]])
    log_var = torch.tensor([[[[0.4, -0.2]]]])
    weights = torch.tensor([[[[3.0, 1.0]]]])
    r = [math.log(2.0), math.log(0.5)]
    nll = [
        0.5 * math.exp(-s) * e**2 + 0.5 * s
        if kind == "gaussian"
        else math.exp(-0.5 * s) * abs(e) + 0.5 * s
        for e, s in zip(r, (0.4, -0.2), strict=True)
    ]
    got = likelihood_error(kind, value, log_var, target, "t1", weights)
    assert got.item() == pytest.approx((3 * nll[0] + nll[1]) / 4, rel=1e-6)


def test_laplace_variance_is_twice_the_squared_scale():
    s = torch.tensor(0.6)
    assert map_std(s, "laplace").item() == pytest.approx(math.sqrt(2 * math.exp(0.6)))
    assert map_std(s, "gaussian").item() == pytest.approx(math.sqrt(math.exp(0.6)))


def test_draw_present_keeps_at_least_one_contrast():
    torch.manual_seed(0)
    present = draw_present(4000, 3, 0.9, torch.device("cpu"))
    assert present.sum(1).min() == 1
    assert draw_present(4000, 3, 0.0, torch.device("cpu")).min() == 1


def _net(**flags):
    return types.SimpleNamespace(**{"predicts_variance": False, "reads_presence": True, **flags})


@pytest.mark.parametrize(
    "net, likelihood, dropout",
    [(_net(), "laplace", 0.0), (_net(predicts_variance=True), "none", 0.0),
     (_net(reads_presence=False), "none", 0.5)],
)  # fmt: skip
def test_half_set_knobs_raise(net, likelihood, dropout):
    cfg = types.SimpleNamespace(likelihood=likelihood, contrast_dropout=dropout)
    with pytest.raises(ValueError):
        check_network(net, cfg)


def test_a_batch_without_the_neighbours_raises():
    from spectramr.infrastructure.training.strategies.multi_param_acquisition import read_neighbors

    with pytest.raises(ValueError, match="stack"):
        read_neighbors({}, torch.device("cpu"))


def test_extras_are_read_from_the_table_and_default_when_absent():
    batch = {
        "acquisition_vector": torch.zeros(2, 2, 12),
        "acquisition_params": [{}, {"averages": torch.tensor([4.0, 2.0]), "minutes": torch.tensor([5.0, 5.0])}],
    }
    out = read_acquisition(batch, torch.device("cpu"), ("nex", "contrast_minutes"))
    assert out.shape == (2, 2, 14)
    assert out[:, :, 12].tolist() == [[0.0, 2.0], [0.0, 1.0]]
    assert out[:, :, 13].tolist() == [[0.0, 0.5], [0.0, 0.5]]


def test_withheld_columns_are_read_as_zero_and_the_batch_is_left_alone():
    batch = {"acquisition_vector": torch.arange(1.0, 25.0).reshape(1, 2, 12)}
    out = read_acquisition(batch, torch.device("cpu"), withheld=("b_value", "echo_train"))
    assert not out[..., [4, 11]].any() and out[..., 10].tolist() == [[11.0, 23.0]]
    assert batch["acquisition_vector"][0, 0, 4] == 5.0
