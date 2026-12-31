import pytest
import torch

from spectramr.infrastructure.training.protocol_policy import (
    information_gain,
    posterior_variance,
    register_protocol_policy,
    run_policy,
    scan_information,
)


def test_posterior_variance_is_the_diagonal_of_the_matrix_posterior():
    torch.manual_seed(0)
    var = torch.rand(1, 1, 4, 1, 1, dtype=torch.float64) + 0.1
    jac = torch.randn(1, 1, 4, 1, 1, dtype=torch.float64)
    noise, f = torch.tensor([[0.3]], dtype=torch.float64), torch.tensor([[0.25]])
    got = posterior_variance(var, jac, noise, f.double()).flatten()
    j = jac.flatten()[None]
    precision = torch.diag(1 / var.flatten()) + 0.25 * j.T @ j / 0.3**2
    assert torch.allclose(got, torch.linalg.inv(precision).diagonal())


def test_a_less_noisy_or_better_sampled_scan_gains_more():
    var, jac = torch.ones(1, 4, 2, 2), torch.ones(1, 3, 4, 2, 2)
    noise, fraction = torch.tensor([[0.1, 0.2, 0.1]]), torch.tensor([[1.0, 1.0, 0.25]])
    gain = information_gain(var, jac, noise, fraction, torch.ones(1, 1, 2, 2))[0]
    assert gain[0] > gain[1] and gain[0] > gain[2]


def _run(name, budget, cost, order=(0, 1, 2)):
    return run_policy(
        name,
        estimate=lambda present: present,
        value=lambda out: torch.tensor([[1.0, 1.0, 10.0]]).expand_as(out),
        cost=torch.tensor([cost]),
        budget=budget,
        order=torch.tensor(order),
        generator=torch.Generator().manual_seed(0),
    )


def test_greedy_takes_the_most_information_per_second_and_fixed_its_order():
    greedy, used, _ = _run("greedy", 3.0, [1.0, 1.0, 2.0])
    assert greedy.tolist() == [[1, 0, 1]] and used.item() == 3.0
    assert _run("fixed", 2.0, [1.0, 1.0, 2.0])[0].tolist() == [[1, 1, 0]]
    assert _run("fixed", 3.0, [1.0, 1.0, 2.0], (0, 2, 1))[0].tolist() == [[1, 0, 1]]
    random, used, _ = _run("random", 10.0, [1.0, 1.0, 2.0])
    assert random.tolist() == [[1, 1, 1]] and used.item() == 4.0


def test_refusals():
    with pytest.raises(ValueError, match="unknown"):
        _run("oracle", 3.0, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="first scan"):
        _run("fixed", 0.5, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="twice"):
        register_protocol_policy("greedy")(lambda score, affordable: score)


def test_scan_information_reads_noise_on_the_target_grid() -> None:
    maps = torch.tensor([1000.0, 80.0, 1.0, 1e-3])[None, :, None, None]
    var, one = torch.full_like(maps, 0.04), torch.ones(1, 1)
    protocols = [(500.0, 15.0, 0.0)]
    coarse = scan_information(
        maps, var, protocols, 0.01 * one, 0.5 * one, 0.25 * one, one[..., None, None]
    )
    full = scan_information(maps, var, protocols, 0.02 * one, one, 0.25 * one, one[..., None, None])
    torch.testing.assert_close(coarse, full)
