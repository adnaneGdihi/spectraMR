"""``_rank_device`` matches the proven rank-binding model on every classified input.

The run device's backend facts (device type, accelerator, single device) come from the live
``backend_for``; the node's CUDA is patched into ``torch.cuda.is_available`` so a binding that
reads it is caught. Run devices, local ranks and node states are enumerated.
"""

from __future__ import annotations

import itertools
from unittest import mock

import pytest
import torch
from bend_toolchain import BEND_ROOT, assert_agrees, assert_covers, bend_bool, cases_program, plant

from spectramr.core.device_backend import backend_for
from spectramr.pipelines import distributed

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "wire" / "rank_device" / "model.bend"

# Type-only run devices: the proven model has no index input. An explicit index is refused
# before this function is reached (see test_an_indexed_run_device_is_refused).
RUN_DEVICES = ["cuda", "mps", "cpu"]
LOCAL_RANKS = [0, 1, 3]
CASES = list(itertools.product(RUN_DEVICES, LOCAL_RANKS, [True, False]))

HOST, REFUSED = 0, 999
KIND = {"cuda": 1, "mps": 2, "cpu": 3}


def _encode(device: torch.device) -> int:
    if not backend_for(device).is_accelerator:
        return HOST
    return 100 * KIND[device.type] + device.index


def _python_side(case, resolve=None) -> int:
    run_device, local_rank, node_cuda = case
    resolve = resolve or distributed._rank_device
    with mock.patch.object(torch.cuda, "is_available", return_value=node_cuda):
        try:
            return _encode(resolve(run_device, local_rank))
        except IndexError:
            return REFUSED


def _bend_call(case) -> str:
    run_device, local_rank, node_cuda = case
    b = backend_for(run_device)
    kind = {"cuda": "M.Cuda{}", "mps": "M.Mps{}", "cpu": "M.Cpu{}"}[b.device_type]
    return (
        f"out(M.rank_device({kind}, {bend_bool(b.is_accelerator)}, {bend_bool(b.single_device)}, "
        f"{bend_bool(node_cuda)}, U32.to_nat({local_rank})))"
    )


_OUT = (
    "def code(k: M.DevType) -> U32:\n  match k:\n"
    "    case M.Cuda{}:\n      100\n    case M.Mps{}:\n      200\n    case M.Cpu{}:\n      300\n"
    "def out(r: M.Rank) -> U32:\n  match r:\n"
    "    case M.OnIndex{+k, +n}:\n      U32.add(code(k), U32.from_nat(n))\n"
    f"    case M.OnHost{{}}:\n      {HOST}\n    case M.Refused{{}}:\n      {REFUSED}\n"
)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[int]:
    calls = [_bend_call(c) for c in CASES]
    return bend_cases("rank_device", cases_program(calls, defs=_OUT), model=MODEL)


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, _python_side, bend_side)


def test_cases_cover_every_route(bend_side) -> None:
    assert_covers(bend_side, {HOST, REFUSED, 100, 101, 103, 200})
    facts = {d: backend_for(d) for d in ("cuda", "mps", "cpu")}
    assert facts["cuda"].is_accelerator and not facts["cuda"].single_device
    assert facts["mps"].is_accelerator and facts["mps"].single_device
    assert not facts["cpu"].is_accelerator


def test_an_indexed_run_device_is_refused() -> None:
    """Owner decision 2026-11-29: a distributed run takes its device from the local rank, so an
    explicit index (``cuda:1``) is refused instead of silently replaced by it. Outside the proven
    model's domain; the proposed law text for it is in PROPOSED_LAWS.md and is not yet proved."""
    with pytest.raises(ValueError, match="names a device index"):
        distributed._rank_device("cuda:1", 0)
    with pytest.raises(ValueError, match="names a device index"):
        distributed._refuse_device_index(torch.device("cuda", 1))


_RETURN = 'return backend.device(local_rank) if backend.is_accelerator else torch.device("cpu")'
_MUTANTS = {
    # The pre-backend shape: a host run bound the node's GPU when the node had one.
    "host_binds_node_cuda": _RETURN.replace(
        'torch.device("cpu")',
        '(torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu"))',
    ),
    "every_rank_on_device_0": _RETURN.replace("device(local_rank)", "device(0)"),
    "rank_type_is_cuda": _RETURN.replace(
        "backend.device(local_rank)", 'torch.device("cuda", local_rank)'
    ),
    "single_device_shared": _RETURN.replace(
        "backend.device(local_rank)", "torch.device(backend.device_type, local_rank)"
    ),
}


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_planted_python_mutation_is_caught(name, bend_side) -> None:
    mutant = plant(distributed, _RETURN, _MUTANTS[name], "_rank_device")
    assert [_python_side(c, resolve=mutant) for c in CASES] != bend_side
