"""The rank-selection binding is spectramr_io's ``select:*`` ops, with one tie rule."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.core import rank_select
from tests.utils.select_spy import observe_select


def test_binds_the_extension_selection_ops() -> None:
    import spectramr_io.selection as sel

    assert (rank_select.topk, rank_select.kthvalue, rank_select.argsort) == (
        sel.topk,
        sel.kthvalue,
        sel.argsort,
    )


def test_ties_keep_index_order_and_values_match_torch() -> None:
    x = torch.tensor([1.0, 3.0, 3.0, 3.0, 0.0, 3.0])
    with observe_select() as calls:
        v, i = rank_select.topk(x, 3)
        order = rank_select.argsort(x, descending=True)
        kth = rank_select.kthvalue(x, 2)
    assert calls == ["select:topk", "select:argsort", "select:kthvalue"]
    assert i.tolist() == [1, 2, 3]
    assert torch.equal(v, torch.topk(x, 3).values)
    assert torch.equal(order, torch.argsort(x, descending=True, stable=True))
    assert torch.equal(kth, torch.kthvalue(x, 2).values)


def test_refuses_an_input_that_requires_grad() -> None:
    with pytest.raises(ValueError, match="requires grad"):
        rank_select.topk(torch.ones(4, requires_grad=True), 2)


def test_kth_scalar_runs_the_host_kernel_and_equals_torch_kthvalue(monkeypatch) -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.rand(3, 50, generator=g)
    x[0, 0] = float("nan")
    seen: list[int] = []
    real = rank_select._native.kth_value
    monkeypatch.setattr(rank_select._native, "kth_value", lambda a, k: seen.append(k) or real(a, k))
    for k in (1, 77, 149):
        assert rank_select.kth_scalar(x, k) == float(torch.kthvalue(x.flatten(), k).values)
    assert math.isnan(rank_select.kth_scalar(x, 150))  # NaN is the largest value
    assert seen == [1, 77, 149, 150]
    with observe_select() as calls:  # half precision is not the host kernel's: it goes through the op
        rank_select.kth_scalar(x.half(), 5)
    assert seen == [1, 77, 149, 150] and calls == ["select:kthvalue"]
