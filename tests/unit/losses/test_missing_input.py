"""A declared loss term whose input never arrives raises in training."""

import pytest
import torch

from spectramr.models.losses.deep_supervision_loss import DeepSupervisionLoss
from spectramr.models.losses.regularizers import HankelLowRankLoss, PhaseSmoothnessComplexLoss
from spectramr.models.losses.vf_losses import MarkerPriorLoss
from spectramr.models.losses.vq_losses import VQGANLoss

_IMG = torch.rand(2, 1, 8, 8)

_CASES = [
    (MarkerPriorLoss, {}, lambda m: m(_IMG, _IMG, None, None), "allow_missing_marker"),
    (DeepSupervisionLoss, {}, lambda m: m([], _IMG), "allow_missing_intermediates"),
    (
        HankelLowRankLoss,
        {"kernel_size": 5},
        lambda m: m(torch.complex(torch.rand(1, 1, 4, 4), torch.rand(1, 1, 4, 4))),
        "allow_undersized_input",
    ),
    (PhaseSmoothnessComplexLoss, {}, lambda m: m(_IMG), "allow_real_input"),
    (
        VQGANLoss,
        {"adversarial_weight": 0.1},
        lambda m: m.compute_discriminator_loss(_IMG, _IMG),
        "allow_missing_discriminator",
    ),
]


@pytest.mark.parametrize(("cls", "kwargs", "call", "opt_out"), _CASES)
def test_the_term_raises_in_training_and_is_zero_in_eval_or_on_opt_out(cls, kwargs, call, opt_out):
    module = cls(**kwargs)
    module.train()
    with pytest.raises(ValueError, match=opt_out):
        call(module)
    module.eval()
    assert float(call(module)) == 0.0
    module.train()
    setattr(module, opt_out, True)
    assert float(call(module)) == 0.0


def test_vqgan_without_an_adversarial_weight_needs_no_discriminator():
    module = VQGANLoss(adversarial_weight=0.0)
    module.train()
    assert float(module.compute_discriminator_loss(_IMG, _IMG)) == 0.0
