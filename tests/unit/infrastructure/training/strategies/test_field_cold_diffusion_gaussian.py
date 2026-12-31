import torch

from spectramr.infrastructure.training.strategies.field_cold_diffusion_gaussian import (
    _sigma_at,
    gaussian_diffusion_sample,
)


def test_sigma_schedule_endpoints() -> None:
    assert _sigma_at(0, 10, 0.01, 1.0) == 0.0
    assert _sigma_at(1, 10, 0.01, 1.0) == 0.01
    assert abs(_sigma_at(10, 10, 0.01, 1.0) - 1.0) < 1e-9


def test_a_longer_sampler_pairs_each_noise_level_with_its_training_time() -> None:
    """At n_steps != train_steps the iterate at time ``u`` must carry the level trained at ``u``."""
    seen: dict[float, float] = {}

    def oracle(x_t, field_strength, contrast_id=None):
        seen[round(float(field_strength[0]), 6)] = float(x_t.std())
        return torch.zeros_like(x_t)

    gaussian_diffusion_sample(
        oracle, torch.zeros(1, 1, 64, 64), n_steps=20, sigma_min=0.01, sigma_max=1.0, train_steps=10
    )
    for t in range(1, 11):
        trained = _sigma_at(t, 10, 0.01, 1.0)
        assert abs(seen[round(t / 10, 6)] / trained - 1.0) < 0.05, t
