"""``CPT4DMR.compute_jacobian_loss`` evaluates the motion network once."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.models.generators.cpt_4dmr.cpt_4dmr import CPT4DMR  # noqa: E402


def test_the_displacement_penalty_runs_the_motion_network_once():
    """The loop of discarded finite-difference forwards (3 per batch element) is gone."""
    torch.manual_seed(0)
    model = CPT4DMR(
        san_hidden_dim=8,
        san_hidden_layers=1,
        tmn_hidden_dim=8,
        tmn_hidden_layers=1,
        use_hash_grid=False,
    )
    calls = []
    model.tmn.register_forward_hook(lambda *_: calls.append(1))
    coords = torch.rand(4, 16, 3)
    time = torch.rand(4, 1)
    loss = model.compute_jacobian_loss(coords, time, torch.rand(4, 1))
    assert len(calls) == 1
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
