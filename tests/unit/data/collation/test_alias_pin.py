"""``AliasPinnedBatch``: torch's pin thread pins a tensor bound to two keys once."""

import pytest
import torch
from torch.utils.data._utils.pin_memory import pin_memory

from spectramr.data.collation.alias_pin import AliasPinnedBatch

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning needs a CUDA host")


def test_torch_reaches_the_batch_own_pin_before_treating_it_as_a_mapping(monkeypatch):
    called = []
    monkeypatch.setattr(
        AliasPinnedBatch, "pin_memory", lambda self, device=None: called.append(1) or {}
    )
    pin_memory(AliasPinnedBatch(x=torch.zeros(1)))
    assert called == [1]


@CUDA
def test_a_tensor_under_two_keys_is_pinned_once_and_others_stay_separate():
    shared, other = torch.arange(6.0), torch.arange(6.0)
    out = pin_memory(AliasPinnedBatch(input=shared, measured_kspace=shared, target=other, n=[1]))
    assert out["input"].is_pinned() and out["input"] is out["measured_kspace"]
    assert out["target"].data_ptr() != out["input"].data_ptr() and out["n"] == [1]
    assert torch.equal(out["target"], other)
