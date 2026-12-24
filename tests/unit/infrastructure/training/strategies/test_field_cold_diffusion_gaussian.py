from spectramr.infrastructure.training.strategies.field_cold_diffusion_gaussian import _sigma_at


def test_sigma_schedule_endpoints() -> None:
    assert _sigma_at(0, 10, 0.01, 1.0) == 0.0
    assert _sigma_at(1, 10, 0.01, 1.0) == 0.01
    assert abs(_sigma_at(10, 10, 0.01, 1.0) - 1.0) < 1e-9
