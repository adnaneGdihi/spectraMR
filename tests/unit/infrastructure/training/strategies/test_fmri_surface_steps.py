"""``fmri_surface_steps``: the step inputs and terms of the fMRI surface strategies."""

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.fmri_surface_steps import (
    log_uniform_sigma,
    noised_hrf,
    noised_spd,
)


def test_the_spd_noising_refuses_non_spd_batches() -> None:
    with pytest.raises(ValueError, match="SPD"):
        noised_spd(SimpleNamespace(), torch.zeros(3, 3))


def test_the_score_target_is_that_of_the_declared_noise() -> None:
    declared = {}
    owner = SimpleNamespace(
        sigma_min=0.1, sigma_max=0.5, _declare_model_input=lambda t, **_: declared.update(t)
    )
    clean = torch.rand(3, 6)
    prepared = noised_hrf(owner, clean, clean)
    sigma = declared["sigma"].view(-1, 1)
    assert torch.equal(prepared.model_input, declared["h_noisy"])
    assert torch.allclose(
        prepared.batch_context["target"], -(prepared.model_input - clean) / sigma.square()
    )


def test_the_noise_levels_match_the_host_copied_bounds_bit_for_bit() -> None:
    lo, hi = torch.tensor(1e-2).log(), torch.tensor(1.7).log()
    torch.manual_seed(3)
    expected = (lo + torch.rand(64) * (hi - lo)).exp()
    torch.manual_seed(3)
    owner = SimpleNamespace(sigma_min=1e-2, sigma_max=1.7)
    assert torch.equal(log_uniform_sigma(owner, 64, torch.device("cpu")), expected)
