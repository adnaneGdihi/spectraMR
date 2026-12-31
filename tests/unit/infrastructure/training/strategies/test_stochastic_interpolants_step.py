"""``stochastic_interpolants_step`` holds the endpoint estimate of the interpolant."""

import torch

from spectramr.infrastructure.training.strategies.engine import Prediction, PreparedInputs
from spectramr.infrastructure.training.strategies.stochastic_interpolants_step import (
    endpoint_pair,
)


def test_the_exact_velocity_gives_the_endpoint() -> None:
    x0, x1, z = (torch.randn(2, 1, 4, 4) for _ in range(3))
    t, sigma, sigma_dot = torch.full((2, 1, 1, 1), 0.3), 0.2, -0.4
    prepared = PreparedInputs(
        (1 - t) * x0 + t * x1 + sigma * z,
        batch_context={
            "t": t,
            "sigma_t": sigma,
            "sigma_dot": sigma_dot,
            "z": z,
            "target": x1,
        },
    )

    pair = endpoint_pair(prepared, Prediction((x1 - x0) + sigma_dot * z))

    torch.testing.assert_close(pair.pred, x1)
