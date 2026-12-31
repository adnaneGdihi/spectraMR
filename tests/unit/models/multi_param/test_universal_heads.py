"""The further heads start neutral and refuse unknown names."""

import pytest
import torch

from spectramr.models.multi_param.universal_heads import ErrorHead, HealthyHead, SynthesisHead


def test_a_fresh_synthesis_head_returns_the_formula_and_errors_their_offsets():
    features, signal = torch.rand(2, 4, 8, 8), torch.rand(2, 3, 8, 8)
    out, log_var = SynthesisHead(4)(features, signal, torch.ones(2, 3, 4))
    torch.testing.assert_close(out, signal)
    assert not log_var.any()
    errors = ErrorHead(4, ["b0_hz", "b1", "delay_us", "motion"])(features)
    assert errors["b1"].shape == (2, 1, 8, 8) and bool((errors["b1"] == 1).all())
    assert errors["delay_us"].shape == (2, 3) and errors["motion_log_var"].shape == (2, 2)
    with pytest.raises(ValueError, match="unknown"):
        ErrorHead(4, ["eddy"])


def test_the_healthy_score_counts_only_acquired_contrasts():
    torch.manual_seed(0)
    net, images = HealthyHead(), torch.rand(1, 2, 16, 16)
    present = torch.tensor([[1.0, 0.0]])
    out = net(images, present)
    torch.testing.assert_close(out["anomaly"], net(images[:, :1], None)["anomaly"])
