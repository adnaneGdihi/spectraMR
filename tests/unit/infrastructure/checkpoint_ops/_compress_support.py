"""Toy models, schema-2 states and contexts for the compress_ptq / prune_static tests."""

from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from spectramr.infrastructure.checkpoint_ops.types import OperationContext
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from spectramr.infrastructure.physics.data_consistency import AdaptiveDataConsistency
from tests.fixtures.manifest_stub import stub_manifest

NORMALIZED = {"enabled": True, "percentile": 99.0, "log_scaling": False}


def net() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(1, 8, 3), nn.ReLU(), nn.ConvTranspose2d(8, 4, 2), nn.Conv2d(4, 3, 1)
    )


class WithPhysics(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.body = nn.Conv2d(1, 4, 3, padding=1)
        self.dc = AdaptiveDataConsistency()


def state_of(
    model: nn.Module, *, ema: nn.Module | None = None, normalization=NORMALIZED, seed=7
) -> dict:
    manifest = stub_manifest(seed=seed)
    manifest["data"]["normalization"] = dict(normalization)
    manifest["lifecycle"] = {"stage": "pretrain", "parents": [], "history": []}
    state = {
        "meta": build_meta(
            role="step", reason="periodic", epoch=1, step=10, fmt="pt",
            topology={"world_size": 1, "parallel_strategy": "none"}, manifest=manifest,
        ),
        "models": {"generator": {k: v.clone() for k, v in model.state_dict().items()}},
    }  # fmt: skip
    if ema is not None:
        state["ema"] = {"generator": {k: v.clone() for k, v in ema.state_dict().items()}}
    return state


def context(state: dict, config, model: nn.Module, *, loaders=None, settings=None, sources=None):
    def load_weights(index: int, part: str) -> None:
        src = (sources or [state])[index]
        model.load_state_dict(src["ema"]["generator"] if part == "ema" else src["models"][part])

    return OperationContext(
        sources=sources or [state], config=config, loaders=loaders or {}, device="cpu",
        model=model, load_weights=load_weights, settings=settings,
    )  # fmt: skip


def settings(domain: str = "image", calibration: Path | None = None) -> SimpleNamespace:
    source = SimpleNamespace(
        calibration_index_path=None if calibration is None else str(calibration)
    )
    return SimpleNamespace(
        training=SimpleNamespace(input_domain=domain), data=SimpleNamespace(source=source)
    )


def write_state(path: Path, state: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    codecs.write(path, state)
    return path
