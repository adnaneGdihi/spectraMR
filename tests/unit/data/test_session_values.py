"""The values of a contrast as a file states them; the refusals are tested on whole files."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.session_values import checked_slice, stated_values


def test_numbers_texts_and_tuples_come_back_in_their_kind():
    found = {"TR_ms": np.float32(500), "voxel_mm": np.ones(3), "noise_sd": [1, 2], "asl": "label"}
    assert stated_values("a", found, 2) == {
        "asl": "label", "TR_ms": 500.0, "voxel_mm": (1.0, 1.0, 1.0), "noise_sd": (1.0, 2.0),
    }  # fmt: skip


def test_a_real_kspace_is_refused():
    with pytest.raises(ValueError, match="not complex"):
        checked_slice("a.h5: slice 0", "kspace", torch.ones(2, 4, 4))
