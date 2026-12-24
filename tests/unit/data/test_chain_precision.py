"""``data/chain_precision.py``: the entry lift and exit narrow of a loader chain, on a plain dict."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.batch_fields import PAIR_MARKER
from spectramr.data.chain_precision import lift, narrow
from spectramr.data.precision import PrecisionPlan


def test_the_default_plan_casts_nothing():
    s = {"input": torch.ones(1, 2, 2), "kspace": torch.ones(1, 2, 2, dtype=torch.complex64)}
    assert lift(s, PrecisionPlan()) == {}
    narrow(s, PrecisionPlan(), {})
    assert s["input"].dtype == torch.float32 and s["kspace"].dtype == torch.complex64


def test_a_narrow_entry_is_lifted_and_returned_at_exit():
    s = {
        "input": torch.ones(1, 2, 2, dtype=torch.float16),
        "label": torch.ones(2, dtype=torch.int64),
    }
    lifted = lift(s, PrecisionPlan())
    assert lifted == {"input": torch.float16} and s["input"].dtype == torch.float32
    narrow(s, PrecisionPlan(), lifted)
    assert s["input"].dtype == torch.float16 and s["label"].dtype == torch.int64


def test_half_mode_pairs_complex_payloads_and_refuses_raw_kspace():
    plan = PrecisionPlan(mode="half", kspace_normalized=True)
    s = {"input": torch.ones(1, 2, 2), "kspace": torch.ones(1, 2, 2, dtype=torch.complex64)}
    narrow(s, plan, lift(s, plan))
    assert s["input"].dtype == torch.float16 and s[PAIR_MARKER] == "kspace"
    with pytest.raises(ValueError, match="without k-space normalization"):
        narrow({"kspace": torch.ones(2, dtype=torch.complex64)}, PrecisionPlan(mode="half"), {})
