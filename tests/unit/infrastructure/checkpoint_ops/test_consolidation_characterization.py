"""Characterization (green) of the existing seams the consolidation operations build on.

Written before any lane-C prototype: EMA swap/restore, the mixed-dtype blend branch, the
checkpoint listing order and the ``infer`` no-grad contract that ``forward_tensor`` must not break.
"""

import torch
from torch import nn

from spectramr.config.schemas.enums import TrainingModeTypes
from spectramr.infrastructure.checkpointing.layout import CheckpointLayout
from spectramr.infrastructure.inference.base_inference_strategy import BaseInferenceStrategy
from spectramr.infrastructure.optimization.ema_blend import blend_shadow
from spectramr.infrastructure.optimization.ema_swap import ema_weights_swapped_in


def _linear(value: float, dtype=torch.float32) -> nn.Linear:
    layer = nn.Linear(2, 2).to(dtype)
    with torch.no_grad():
        layer.weight.fill_(value)
        layer.bias.fill_(value)
    return layer


def test_ema_swap_installs_the_shadow_then_restores_the_live_weights():
    live, shadow = _linear(1.0), _linear(5.0)
    with ema_weights_swapped_in(live, shadow):
        assert torch.all(live.weight == 5.0)
    assert torch.all(live.weight == 1.0)
    assert torch.all(live.bias == 1.0)


def test_blend_keeps_a_fp32_shadow_fp32_when_the_live_model_is_half():
    shadow, live = _linear(0.0), _linear(1.0, torch.float16)
    blend_shadow(shadow, live, 0.75)
    assert shadow.weight.dtype is torch.float32
    assert torch.allclose(shadow.weight, torch.full((2, 2), 0.25))


def test_a_streaming_mean_by_blend_equals_the_arithmetic_mean():
    shadow = _linear(1.0)
    for n, value in enumerate((2.0, 6.0), start=1):
        blend_shadow(shadow, _linear(value), n / (n + 1))
    assert torch.allclose(shadow.weight, torch.full((2, 2), 3.0), atol=1e-6)


def test_entries_sort_by_file_name_not_by_step_number(tmp_path):
    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    for name in (
        "step_00000010.pt",
        "step_00000002.pt",
        "best.pt",
        "step_100000000.pt",
        "notes.txt",
    ):
        (ckpt / name).write_bytes(b"x")
    got = [(e.role, e.step) for e in CheckpointLayout.for_run(tmp_path).entries()]
    # best sorts first; a 9-digit step sorts before 8 digits ending in a larger digit
    assert got == [("best", None), ("step", 2), ("step", 10), ("step", 100000000)]


class _Spy(BaseInferenceStrategy):
    def __init__(self, model):
        super().__init__(model, torch.device("cpu"), {})
        self.grad_in_run: bool | None = None

    @property
    def training_mode(self) -> TrainingModeTypes:
        return TrainingModeTypes.reconstruction

    def preprocess_input(self, input_tensor, **kwargs):
        return input_tensor

    def run_inference(self, input_tensor, **kwargs):
        self.grad_in_run = torch.is_grad_enabled()
        return self.model(input_tensor)

    def postprocess_output(self, output_tensor, **kwargs):
        return output_tensor.detach().cpu()


def test_infer_runs_the_forward_under_no_grad_and_returns_a_cpu_tensor():
    model = nn.Linear(3, 3)
    strategy = _Spy(model)
    out = strategy.infer(torch.randn(2, 3))
    assert strategy.grad_in_run is False
    assert not out.requires_grad
    assert out.device.type == "cpu"
    assert all(p.requires_grad for p in model.parameters())
