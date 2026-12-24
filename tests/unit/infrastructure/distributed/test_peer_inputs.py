"""Model-parallel peers with different inputs are refused, on 2 real ranks (gloo, CPU)."""

from __future__ import annotations

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

pytestmark = [pytest.mark.unit]


def _worker(rank: int, init: str, out: str) -> None:
    import torch.distributed as dist

    from spectramr.infrastructure.distributed.peer_inputs import check_first_input, peers_agree

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init}", rank=rank, world_size=2)
    group, seen = dist.group.WORLD, []
    same, own = torch.arange(6.0).view(1, 6), torch.arange(6.0).view(1, 6) + rank
    seen.append(peers_agree((same, None, torch.tensor(rank)), group))  # integers are not compared
    seen.append(not peers_agree((same, own), group))
    seen.append(not peers_agree((torch.complex(same, own),), group))
    for x, refused in ((same, False), (own, True)):
        layer = nn.Linear(6, 2)
        check_first_input(layer, group, "tensor")
        try:
            layer(x)
            seen.append(not refused)
            layer(own)  # only the first forward is compared
        except RuntimeError as exc:
            seen.append(refused and "data-parallel rank" in str(exc))
    torch.save(seen, f"{out}.{rank}")
    dist.destroy_process_group()


def test_peers_with_different_inputs_are_refused_on_every_rank():
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        mp.spawn(_worker, args=(os.path.join(tmp, "init"), out), nprocs=2)
        assert [torch.load(f"{out}.{r}") for r in (0, 1)] == [[True] * 5] * 2
