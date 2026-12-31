"""Default validation applies the model-domain conversion training applies (audit B0-5)."""

from types import SimpleNamespace

import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    MetricsMixin,
    validation_prepared_input,
)
from spectramr.infrastructure.training.strategies.mixins.validation import ValidationMixin


class _Stub(KspaceMixin):
    config = SimpleNamespace(
        model=SimpleNamespace(model_domain="image", input_type="kspace"), adapters=None
    )


def test_kspace_input_reaches_an_image_model_as_an_image():
    image = torch.rand(1, 1, 8, 8)
    kspace = fft2c(torch.complex(image, torch.zeros_like(image)))
    out = validation_prepared_input(_Stub(), kspace)
    assert torch.allclose(out[:, 0], image[:, 0], atol=1e-5)


class _Computer:
    def get_metric_names(self):
        return ["psnr"]


class _Val(KspaceMixin, MetricsMixin, ValidationMixin):
    """Drives the real ``MetricsMixin.validation_step``; records what the generator is fed."""

    config = _Stub.config
    device = torch.device("cpu")
    validation_metrics_computer = _Computer()

    def __init__(self, prepares: bool) -> None:
        self.prepares_model_input = prepares
        self.loop_state = LoopState()
        self.env = SimpleNamespace(generator=SimpleNamespace(eval=lambda: None, train=lambda: None))
        self.fed = None

    def _validation_chained_pair(self, x, y):
        return x, y

    def _validation_generator_forward(self, x, batch_idx=None):
        self.fed = x
        return x

    def _score_validation_output(self, out, target):
        return {}

    def _compute_losses(self, *args, **kwargs):
        return {"g_total_loss": torch.tensor(0.0)}, {}


def _kspace_batch():
    image = torch.rand(1, 1, 8, 8)
    return fft2c(torch.complex(image, torch.zeros_like(image))), image


def test_default_validation_step_prepares_when_training_does():
    kspace, image = _kspace_batch()
    s = _Val(prepares=True)
    s.validation_step(kspace, image)
    assert not s.fed.is_complex() and torch.allclose(s.fed[:, 0], image[:, 0], atol=1e-5)


def test_default_validation_step_leaves_input_alone_when_training_does_not_prepare():
    kspace, image = _kspace_batch()
    s = _Val(prepares=False)
    s.validation_step(kspace, image)
    assert s.fed.is_complex() and torch.equal(s.fed, kspace)
