"""Parity of the plane sequence collate with ``SequenceCollateStrategy``."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.collation.strategies import SequenceCollateStrategy as Owner
from spectramr.data.plane.collation.sequence import SequenceCollateStrategy
from tests.unit.data.plane.collation._same import assert_same, raised


def _seqs(lengths, rest=(3,), dtype=torch.float32):
    return [
        {"sequence": (torch.arange(n * 3, dtype=torch.float64).reshape(n, *rest) + k).to(dtype)}
        for k, n in enumerate(lengths)
    ]


@pytest.mark.parametrize("mode", ["zeros", "repeat"])
@pytest.mark.parametrize("max_length", [None, 3, 0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.complex64])
def test_pad_truncate_mask_and_lengths(mode, max_length, dtype):
    kw = {"padding_mode": mode, "max_length": max_length, "pad_token_id": 7}
    batch = _seqs([2, 5, 4], dtype=dtype)
    assert_same(SequenceCollateStrategy(**kw).collate(batch), Owner(**kw).collate(batch))
    one = batch[:1]
    assert_same(SequenceCollateStrategy(**kw).collate(one), Owner(**kw).collate(one))


def test_errors_and_buffers():
    for batch in (
        [],
        [{"sequence": torch.zeros(2, 3)}, {"sequence": torch.zeros(3, 4)}],
        [{"x": torch.zeros(2)}],
    ):
        assert raised(SequenceCollateStrategy().collate, batch) == raised(Owner().collate, batch)
    empty = [{"sequence": torch.zeros(0, 3)}, {"sequence": torch.ones(2, 3)}]
    kw = {"padding_mode": "repeat"}
    assert raised(SequenceCollateStrategy(**kw).collate, empty) == raised(
        Owner(**kw).collate, empty
    )
    with pytest.raises(ValueError, match="Unknown padding mode: wrap"):
        SequenceCollateStrategy(padding_mode="wrap")
    s = SequenceCollateStrategy()
    batch = _seqs([2, 4])
    out = {k: torch.empty(shape, dtype=d) for k, (shape, d) in s.layout(batch).items()}
    got = s.collate(batch, out=out)
    assert all(got[k] is out[k] for k in out)
    assert_same(got, Owner().collate(batch))
