"""Inputs and rank agreement for the gradient-conflict recorder (single process).

The two-rank halves (a planted term mismatch, FSDP2's unsharded leaves) run on CPU gloo in
``tests/unit/infrastructure/distributed/test_gradient_conflict_fsdp_gloo.py``.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.gradient_conflict_inputs import (
    accumulate_gram,
    agree_on_terms,
    check_graph_leaves,
    fail_together,
    fsdp_unsharded_leaves,
    term_signature,
)

pytestmark = pytest.mark.unit


def _sig(names: list[str], **kw: bool) -> int:
    return term_signature(names, **{"has_total": True, "has_loss": True, "has_model": True, **kw})


def test_the_signature_sees_order_names_and_every_branch_input() -> None:
    base = _sig(["l1", "tv"])
    assert base == _sig(["l1", "tv"])
    assert len({base, _sig(["tv", "l1"]), _sig(["l1"]), _sig(["l1", "tv"], has_total=False),
                _sig(["l1", "tv"], has_loss=False), _sig(["l1", "tv"], has_model=False)}) == 6  # fmt: skip


def test_agreement_is_a_no_op_without_a_process_group() -> None:
    assert not torch.distributed.is_initialized()
    agree_on_terms(3, _sig(["a"]), step="g")


def test_the_gram_matches_the_per_term_gradients() -> None:
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 3)
    out = lin(torch.randn(5, 4))
    terms = [out.pow(2).mean(), out.sum(), -out.sum()]
    params = list(lin.parameters())
    gram = torch.zeros(3, 3)
    accumulate_gram(gram, terms, params)
    flat = torch.stack([torch.cat([g.reshape(-1) for g in torch.autograd.grad(t, params, retain_graph=True)])
                        for t in terms])  # fmt: skip
    torch.testing.assert_close(gram, flat @ flat.T)
    assert all(p.grad is None for p in params)


def test_an_unused_plain_parameter_is_allowed() -> None:
    used, unused = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2))
    check_graph_leaves([used, unused], [(used * 2).sum()])


def test_inputs_the_loss_never_reaches_raise() -> None:
    a, b = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2))
    with pytest.raises(RuntimeError, match="2 of 2 scoped inputs are not leaves"):
        check_graph_leaves([a, b], [(torch.nn.Parameter(torch.ones(2)) * 2).sum()])


def test_an_off_graph_shard_raises_even_when_others_are_reached() -> None:
    used, shard = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2))
    shard.device_mesh = object()  # what marks a DTensor shard
    with pytest.raises(RuntimeError, match=r"\(1 DTensor shards\)"):
        check_graph_leaves([used, shard], [(used * 2).sum()])


def test_an_unsharded_model_has_no_fsdp_leaves() -> None:
    lin = torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="belong to no FSDP2 unit"):
        fsdp_unsharded_leaves(lin, list(lin.parameters()))


def test_a_failure_raises_locally_without_a_process_group() -> None:
    fail_together(None, torch.tensor(False), step="g", flag_reason=lambda: "unused")
    with pytest.raises(RuntimeError, match="the flag's reason"):
        fail_together(None, torch.tensor(True), step="g", flag_reason=lambda: "the flag's reason")
    with pytest.raises(KeyError, match="own"):
        fail_together(KeyError("own"), None, step="g", flag_reason=lambda: "unused")


def test_collective_device_comes_from_the_accelerator_backend(monkeypatch) -> None:
    from spectramr.infrastructure.training.gradient_conflict_inputs import _collective_device
    from tests.utils.fake_cuda_backend import FakeCudaBackend, replace_backend

    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "nccl")
    previous = replace_backend(FakeCudaBackend(current=1))
    try:
        assert _collective_device() == torch.device("cuda", 1)
    finally:
        replace_backend(previous)
