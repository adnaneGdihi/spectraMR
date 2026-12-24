"""The TensorBoard image path: a delegate on the class, a per-call collaborator, ordered stages."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import torch

from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    prediction_scale,
    tb_images,
)

from .._diffusion_source import sources


def test_the_delegate_builds_the_collaborator_per_call_from_the_host() -> None:
    src = inspect.getsource(DiffusionTrainingStrategy._log_validation_images_to_tensorboard)
    assert "TensorBoardImageLogger(self).log(" in src
    assert not any("tb_logger" in name for name in vars(DiffusionTrainingStrategy))


def test_a_host_without_a_logging_service_returns_before_any_stage() -> None:
    tensor = torch.zeros(1, 1, 2, 2)
    out = DiffusionTrainingStrategy._log_validation_images_to_tensorboard(
        SimpleNamespace(), tensor, tensor, None, {}
    )
    assert out is None


def test_stages_run_in_the_original_order() -> None:
    src = inspect.getsource(tb_images._log)
    assert src.index("render_images(") < src.index("log_panels(") < src.index("save_images(")


def test_the_step_counter_is_still_written_on_the_host() -> None:
    assert "self.validation_step_count = " in sources("tb_images", "tb_panels")


def test_prediction_scale_helpers_are_bound_into_the_class_body() -> None:
    cls_dict = vars(DiffusionTrainingStrategy)
    assert cls_dict["_validation_image_step"] is prediction_scale._validation_image_step
    for name in ("_measure_prediction_scale", "_resolve_federated_target_start"):
        assert isinstance(cls_dict[name], staticmethod)
        assert cls_dict[name].__func__ is getattr(prediction_scale, name)


def _record(batch_idx: int, tensors: tuple[torch.Tensor, ...], monkeypatch) -> tuple[list, dict]:
    """``(batch sizes rendered, what the recorder was fed)`` for one logging call."""
    from unittest.mock import MagicMock

    from spectramr.infrastructure.training.strategies.mixins import metrics_mixin

    fed: dict = {}
    monkeypatch.setattr(metrics_mixin, "feed_report_case_recorder", lambda _r, **kw: fed.update(kw))
    rendered: list[int] = []
    real = tb_images.render_images

    def _spy(host, start, is_image, max_images, predictions, targets):
        rendered.append(predictions.shape[0])
        return real(host, start, is_image, max_images, predictions, targets)

    monkeypatch.setattr(tb_images, "render_images", _spy)
    host = MagicMock()
    host._resolve_federated_target_start = lambda *a: None
    host._report_case_recorder = SimpleNamespace(enabled=True)
    host._per_case_metric_sink = None
    host.logging_service._writer = None
    host.logging_service.logger.isEnabledFor = lambda _level: False
    host.metrics_service.save_images_batch.return_value = ([], [])
    predictions, targets, inputs = tensors
    tb_images._log(host, predictions, targets, inputs, {}, batch_idx=batch_idx)
    return rendered, fed


def test_past_batch_zero_only_the_recorded_sample_is_rendered(monkeypatch) -> None:
    g = torch.Generator().manual_seed(1)
    tensors = tuple(torch.randn(5, 4, 32, 24, generator=g) for _ in range(3))
    with monkeypatch.context() as scope:
        full_sizes, full = _record(0, tensors, scope)
    with monkeypatch.context() as scope:
        sizes, fed = _record(1, tensors, scope)
    assert (full_sizes, sizes) == ([5], [1])  # batch 0 also saves its images
    for name in ("predictions", "targets", "inputs"):
        assert torch.equal(fed[name], full[name][:1])


def test_first_sample_leaves_a_bare_plane_alone() -> None:
    plane = torch.rand(6, 6)
    assert tb_images._first_sample(plane) is plane
    assert tb_images._first_sample(torch.rand(3, 6, 6)).shape == (1, 6, 6)
