"""What the gradient-conflict recorder differentiates, and the checks that keep ranks paired.

Every rank runs the same extra ``autograd.grad`` calls in the same order, so any collective
a backend runs inside them (FSDP2's per-unit all-gather) pairs up across ranks.
:func:`agree_on_terms` makes that order a checked fact before the measurement and
:func:`fail_together` makes any failure after it stop every rank, so no rank waits alone in
the real backward; :func:`fsdp_unsharded_leaves` picks FSDP2's on-graph parameters;
:func:`check_graph_leaves` refuses inputs the loss cannot reach.
"""

from __future__ import annotations

import csv
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from spectramr.core.device_backend import current_accelerator_backend

__all__ = [
    "accumulate_gram",
    "agree_on_terms",
    "append_csv_rows",
    "check_csv_header",
    "check_graph_leaves",
    "fail_together",
    "fsdp_unsharded_leaves",
    "sum_mismatch",
    "sum_mismatch_message",
    "term_signature",
]

#: |loss - sum of reported terms| allowed, relative to |loss|: the same sum in the same order.
_RTOL, _ATOL = 1e-4, 1e-6


def sum_mismatch(loss: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    """On device: the loss is finite and differs from the sum of its reported terms."""
    finite = torch.isfinite(loss) & torch.isfinite(total)
    return finite & ((loss - total).abs() > _RTOL * loss.abs() + _ATOL)


def sum_mismatch_message(name: str, loss: float, total: float) -> str:
    return (
        f"gradient_conflict: step {name!r} returned loss {loss:.6g}, but its reported weighted "
        f"terms sum to {total:.6g}: the strategy adds a term outside _stack_components/"
        "report_weighted_terms (so not reports_loss_terms)."
    )


def check_csv_header(path: Path, fields: Sequence[str]) -> None:
    """A resumed run appends: an existing CSV must carry this version's columns."""
    if path.exists():
        with path.open(newline="") as fh:
            head = tuple(next(csv.reader(fh), ()))
        if head and head != tuple(fields):
            raise RuntimeError(
                f"gradient_conflict: {path} has columns {list(head)}, not {list(fields)}; "
                "move it aside to resume."
            )


def append_csv_rows(path: Path, fields: Sequence[str], rows: Sequence[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(fields)
        writer.writerows(rows)


def _flat(g: torch.Tensor) -> torch.Tensor:
    return (torch.view_as_real(g) if g.is_complex() else g).reshape(-1).float()


def accumulate_gram(
    gram: torch.Tensor, terms: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor]
) -> None:
    """Add the K x K Gram of the terms' gradients w.r.t. ``inputs`` into ``gram``, in place.

    One ``autograd.grad`` per term, in order, never writing ``.grad``. Peak extra memory is
    K full gradient sets of the inputs (K x their element count x the parameter dtype size):
    every pair needs a dot product, so all K stay live, and the inputs are FSDP2's unsharded
    parameters, not the shards. An input a term does not reach counts as zero.
    """
    grads = [torch.autograd.grad(t, inputs, retain_graph=True, allow_unused=True) for t in terms]
    for j, p in enumerate(inputs):
        rows = [g[j] for g in grads]
        if all(r is None for r in rows):
            continue
        s = torch.stack([_flat(r) if r is not None else _flat(torch.zeros_like(p)) for r in rows])
        gram.addmm_(s, s.T)


def term_signature(
    names: Sequence[str], *, has_total: bool, has_loss: bool, has_model: bool
) -> int:
    """CRC32 of the ordered term names and of every input a rank branches on alone.

    Ordered, not sorted: the K backwards run in report order, and two orders of terms that
    reach different units would gather them in different orders on different ranks.
    """
    text = "\x1f".join(names) + f"\x1e{has_total:d}{has_loss:d}{has_model:d}"
    return zlib.crc32(text.encode())


def _multi_rank() -> bool:
    dist = torch.distributed
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _collective_device() -> torch.device | None:
    nccl = torch.distributed.get_backend() == "nccl"
    return current_accelerator_backend().device() if nccl else None


def fail_together(
    error: BaseException | None,
    flag: torch.Tensor | None,
    *,
    step: str,
    flag_reason: Callable[[], str],
) -> None:
    """Raise on every rank when any rank failed after the term agreement; else return.

    ``error`` is this rank's exception from the measurement, ``flag`` a device boolean
    (the loss-vs-terms check) whose message ``flag_reason`` builds only when it is set.
    One all-reduce (MAX) and one host read per sampled closure. A rank that failed
    raises its own reason, every other rank names it. Without a multi-rank group the
    local failure raises alone (one host read of ``flag``). It cannot pair a failure among
    FSDP2's extra backwards: the other ranks are then inside an all-gather and stop on the
    transport's error or the NCCL watchdog timeout instead.
    """
    if not _multi_rank():
        if error is not None:
            raise error
        if flag is not None and bool(flag):
            raise RuntimeError(flag_reason())
        return
    dist, device = torch.distributed, _collective_device()
    bad = (
        torch.zeros((), dtype=torch.int64, device=device)
        if flag is None
        else flag.to(device, torch.int64)
    )
    mine = torch.stack([torch.tensor(int(error is not None), device=device), bad.reshape(())])
    who = torch.where(mine.max() > 0, dist.get_rank(), -1).to(torch.int64).reshape(1)
    local = torch.cat([mine, who])
    peers = local.clone()
    dist.all_reduce(peers, op=dist.ReduceOp.MAX)
    _, local_bad, _, any_error, any_bad, peer = torch.cat([local, peers]).tolist()
    if error is not None:
        raise error
    if local_bad:
        raise RuntimeError(flag_reason())
    if any_error or any_bad:
        raise RuntimeError(
            f"gradient_conflict: rank {peer} failed in step {step!r} (see its log); every rank "
            "stops here, so none waits alone in the real backward."
        )


def agree_on_terms(
    count: int, signature: int, *, step: str, error: BaseException | None = None
) -> None:
    """Raise on every rank unless all ranks measure the same terms in the same order and
    none failed preparing them (``error``, raised as is on its own rank).

    One all-reduce (MAX of ``[K, crc, -K, -crc, failed, rank]``) and one host read per
    sampled closure, before the extra backwards and any branch a rank could take alone.
    Without a multi-rank process group it only raises ``error``.
    """
    if not _multi_rank():
        if error is not None:
            raise error
        return
    dist, device = torch.distributed, _collective_device()
    failed = error is not None
    mine = torch.tensor([count, signature], dtype=torch.int64, device=device)
    tail = torch.tensor([int(failed), dist.get_rank() if failed else -1], device=device)
    both = torch.cat([mine, -mine, tail.to(torch.int64)])
    dist.all_reduce(both, op=dist.ReduceOp.MAX)
    hi_k, hi_sig, lo_k, lo_sig, any_failed, peer = both.tolist()  # the one host read
    if error is not None:
        raise error
    if any_failed:
        raise RuntimeError(
            f"gradient_conflict: rank {peer} failed preparing step {step!r} (see its log); "
            "every rank stops before the extra backwards."
        )
    if hi_k != -lo_k or hi_sig != -lo_sig:
        raise RuntimeError(
            f"gradient_conflict: ranks disagree on the terms of step {step!r} (term count "
            f"{-lo_k}..{hi_k}; this rank: {count}). Each rank would run a different sequence "
            "of extra backwards, and any collective inside them would mispair. Report the "
            "same terms on every rank (a weight of exactly 0 drops a term)."
        )


def fsdp_unsharded_leaves(model: Any, params: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """FSDP2's on-graph leaf for each scoped parameter: ``FSDPParam._unsharded_param``.

    After forward an FSDP2 module may expose its sharded DTensors, which are not on the
    graph, so differentiating them measures nothing. The unsharded parameter is a
    persistent ``nn.Parameter`` whose storage FSDP2 frees and refills. Private API,
    verified on torch 2.13.0 (``_fsdp_param.py`` ``init_unsharded_param``); a missing
    attribute raises.
    """
    from torch.distributed.fsdp import FSDPModule

    by_id: dict[int, torch.Tensor] = {}
    try:
        for module in model.modules():
            if not isinstance(module, FSDPModule):
                continue
            for group in module._get_fsdp_state()._fsdp_param_groups:
                for fp in group.fsdp_params:
                    leaf = fp._unsharded_param
                    by_id[id(fp.sharded_param)] = by_id[id(leaf)] = leaf
    except AttributeError as exc:
        raise RuntimeError(
            f"gradient_conflict: FSDP2's private layout changed under torch {torch.__version__} "
            f"(verified on 2.13.0): {exc}. Disable the diagnostic for this arm."
        ) from exc
    missing = [i for i, p in enumerate(params) if id(p) not in by_id]
    if missing:
        raise RuntimeError(
            f"gradient_conflict: {len(missing)} of {len(params)} scoped parameters belong to "
            "no FSDP2 unit, so their on-graph leaf is unknown. Is the model sharded with "
            "fully_shard (parallel.strategy='fsdp')?"
        )
    return [by_id[id(p)] for p in params]


def _reachable_leaves(roots: Sequence[torch.Tensor]) -> set[int]:
    seen, leaves = set(), set()
    stack = [t.grad_fn for t in roots]
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        variable = getattr(fn, "variable", None)  # AccumulateGrad
        if variable is not None:
            leaves.add(id(variable))
        stack.extend(nxt for nxt, _ in fn.next_functions)
    return leaves


def check_graph_leaves(inputs: Sequence[torch.Tensor], terms: Sequence[torch.Tensor]) -> None:
    """Raise when the inputs are not the graph's leaves.

    A plain parameter the terms do not reach is unused this step and contributes zero, as
    in an unarmed backward. A DTensor the terms do not reach is an off-graph shard (the
    FSDP2 shape that measured nothing and wrote NaN), and no input reached at all
    measures nothing: both raise.
    """
    reached = _reachable_leaves(terms)
    off = [i for i, t in enumerate(inputs) if id(t) not in reached]
    shards = [i for i in off if hasattr(inputs[i], "device_mesh")]  # a DTensor
    if shards or (inputs and len(off) == len(inputs)):
        raise RuntimeError(
            f"gradient_conflict: {len(off)} of {len(inputs)} scoped inputs are not leaves of "
            f"the loss graph ({len(shards)} DTensor shards), so their term gradients would be "
            "None and the cosines NaN. Under FSDP2 the inputs must be the unsharded parameters."
        )
