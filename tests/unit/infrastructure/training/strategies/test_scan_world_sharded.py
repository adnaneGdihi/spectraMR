"""The scan world model split over two processes against one: the step and the scores."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from spectramr.core.scan_blocks import BLOCKS, DIRECTIONS, block_order, instances_of
from spectramr.infrastructure.distributed.fsdp_wrap import maybe_wrap_with_fsdp
from spectramr.infrastructure.distributed.mesh import build_parallel_mesh
from spectramr.infrastructure.distributed.pass_gather import gather_over_data_ranks
from spectramr.infrastructure.distributed.state_io import FSDPStateIO
from spectramr.infrastructure.training.strategies.scan_world_batch import session_blocks
from spectramr.infrastructure.training.strategies.scan_world_scoring import score_directions
from tests.utils.gloo_ranks import run_ranks

from .test_scan_world_strategy import S, batch, network


def _wrapped() -> torch.nn.Module:
    fsdp = SimpleNamespace(
        enabled=True, sharding_strategy="full_shard", auto_wrap_policy="declared_blocks",
        transformer_layer_cls=[], min_num_params=1, cpu_offload=False, mixed_precision=None,
        reduce_dtype="float32",
    )  # fmt: skip
    axes = SimpleNamespace(non_dp_size=1, tensor=1, context=1, spatial=1, pipeline=1)
    parallel = SimpleNamespace(strategy="fsdp", fsdp=fsdp, mesh=axes)
    mesh = build_parallel_mesh(
        parallel, device_type="cpu", world_size=2, local_world_size=2
    ).device_mesh
    return maybe_wrap_with_fsdp(network(), parallel, None, torch.device("cpu"), mesh=mesh)


def _train_and_score(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    blocks = session_blocks(batch(), list(BLOCKS), torch.device("cpu"))
    adam, scans = torch.optim.Adam(model.parameters(), lr=0.01, eps=1.0), blocks["scan"][0]
    for direction in DIRECTIONS:
        torch.manual_seed(1)  # the order of the blocks
        order = block_order(direction, instances_of(list(BLOCKS), S))
        out = model(scans.squeeze(2), blocks=blocks, order=order)
        sum(part["mean"].square().mean() for part in out.values() if "mean" in part).backward()
        adam.step()
        adam.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        return score_directions(model, blocks)


def _run(rank: int, world: int) -> dict:
    model = _wrapped()
    scores = _train_and_score(model)
    weights = gather_over_data_ranks((FSDPStateIO().model_state(model),))[0][0]
    return {"scores": scores, "weights": weights}


def test_a_sharded_model_takes_the_same_steps_and_has_the_same_scores() -> None:
    first, second = run_ranks(_run)
    model = network()
    want = _train_and_score(model)
    for found in (first, second):
        assert found["scores"].keys() == want.keys()
        for name, value in want.items():
            torch.testing.assert_close(found["scores"][name], value, atol=1e-5, rtol=1e-4)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(first["weights"][name], value, atol=1e-6, rtol=1e-5)
