"""The feature matching of :mod:`spectramr.models.adaptation.federated`."""

import torch

from spectramr.models.adaptation.federated import LatentAligner


def test_the_covariance_term_trains_the_features():
    torch.manual_seed(0)
    features = torch.randn(16, 3)
    matcher = LatentAligner()
    # The mean already matches, so only the covariance can move the features.
    features = (features - features.mean(dim=0)).requires_grad_()
    target = {"mean": features.detach().mean(dim=0) + 1e-3, "cov": torch.eye(3) * 4}
    loss = matcher.feature_matching_loss(features, target)
    with_cov = torch.autograd.grad(loss, features)[0]
    del target["cov"]
    loss = matcher.feature_matching_loss(features, target)
    without = torch.autograd.grad(loss, features)[0]
    assert (with_cov - without).norm() > 0.1
