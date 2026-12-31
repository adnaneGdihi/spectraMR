"""Shared builders for the lane-C operation prototype tests (SPEC-LIFECYCLE-001 C1-C4, F5)."""

import copy
import hashlib

import torch
from torch import nn

from spectramr.config.schemas.enums import TrainingModeTypes
from spectramr.infrastructure.checkpoint_ops.types import OperationContext
from spectramr.infrastructure.inference.base_inference_strategy import BaseInferenceStrategy
from spectramr.models.blocks.kan_layer import KANLayer


def task(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, generator=g)
    return x, torch.sin(x.sum(1, keepdim=True))


def batches(n_batches: int = 4, size: int = 16, seed: int = 1) -> list[dict[str, torch.Tensor]]:
    x, y = task(n_batches * size, seed)
    return [
        {"input": x[i * size : (i + 1) * size], "target": y[i * size : (i + 1) * size]}
        for i in range(n_batches)
    ]


def mlp(init_seed: int) -> nn.Module:
    torch.manual_seed(init_seed)
    return nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 1))


def fit(model: nn.Module, steps: int, *, lr: float, data_seed: int) -> nn.Module:
    x, y = task(64, data_seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        opt.step()
    return model


def pretrained(init_seed: int) -> nn.Module:
    return fit(mlp(init_seed), 300, lr=1e-2, data_seed=0)


def fine_tuned(parent: nn.Module, data_seed: int) -> nn.Module:
    return fit(copy.deepcopy(parent), 30, lr=1e-3, data_seed=data_seed)


def _clone(sd: dict) -> dict:
    return {k: v.detach().clone() for k, v in sd.items()}


def run_state(
    model: nn.Module,
    *,
    ema: nn.Module | None = None,
    fingerprint: str = "fp-root",
    released_part: str | None = None,
) -> dict:
    lifecycle: dict = {
        "stage": "pretrain",
        "parents": [{"run_id": "r0", "config_fingerprint": fingerprint, "file_sha256": "0" * 64}],
        "history": [],
    }
    if released_part is not None:
        lifecycle["released_part"] = released_part
    state: dict = {
        "meta": {"manifest": {"lifecycle": lifecycle}},
        "models": {"generator": _clone(model.state_dict())},
    }
    if ema is not None:
        state["ema"] = {"generator": _clone(ema.state_dict())}
    return state


def context(
    states: list[dict], config, loaders: dict, model: nn.Module, forward=None
) -> OperationContext:
    def load_weights(index: int, part: str) -> None:
        src = states[index]
        model.load_state_dict(src["ema"]["generator"] if part == "ema" else src["models"][part])

    return OperationContext(
        sources=states,
        config=config,
        loaders=loaders,
        device="cpu",
        model=model,
        load_weights=load_weights,
        forward=forward if forward is not None else model,  # a strategy whose forward is the model's
    )


def checksum(state_dict: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state_dict):
        h.update(key.encode())
        h.update(state_dict[key].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class TripwireLoader:
    """A loader that must never be touched: iterating or sizing it fails the test."""

    def __iter__(self):
        raise AssertionError("the test loader was read (G14)")

    def __len__(self):
        raise AssertionError("the test loader was read (G14)")


class GraphStrategy(BaseInferenceStrategy):
    """An inference strategy whose ``forward_tensor`` is the model's forward, graph kept."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model, torch.device("cpu"), {})

    @property
    def training_mode(self) -> TrainingModeTypes:
        return TrainingModeTypes.reconstruction

    def preprocess_input(self, input_tensor, **kwargs):
        return input_tensor

    def run_inference(self, input_tensor, **kwargs):
        return self.model(input_tensor)

    def postprocess_output(self, output_tensor, **kwargs):
        return output_tensor


def kan_pair() -> tuple[nn.Module, nn.Module, torch.Tensor]:
    """One smooth function on two knot grids, the second over half the range, and inputs in both."""
    torch.manual_seed(0)
    first = nn.Sequential(KANLayer(4, 1, grid_size=8))
    ramp = torch.linspace(0.0, 2.0, first[0].spline_weight.shape[-1])
    first[0].spline_weight.data = torch.sin(ramp + torch.rand(1, 4, 1))
    second, x = copy.deepcopy(first), 0.9 * torch.rand(4000, 4)
    second[0].update_grid_from_samples(x)
    return first, second, x


def assert_draws(model: nn.Module, state: dict, x: torch.Tensor, want: torch.Tensor) -> None:
    model.load_state_dict(state)
    with torch.no_grad():
        assert (model(x) - want).abs().max() < 1e-3 * want.std()
