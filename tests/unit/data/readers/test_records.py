"""``readers/records.py``: the facade's record types, one class object wherever imported."""

from __future__ import annotations

import numpy as np

from spectramr.data.readers import records, registry


def test_registry_exposes_the_same_record_classes():
    for name in ("RawRecord", "ArrayHeader", "ReadAttrs", "READ_ATTR_KEYS"):
        assert getattr(registry, name) is getattr(records, name)


def test_header_equality_ignores_the_affine_array():
    a = records.ArrayHeader(None, (2, 3), np.dtype("<f4"), affine=np.eye(4))
    b = records.ArrayHeader(None, (2, 3), np.dtype("<f4"), affine=2 * np.eye(4))
    assert a == b and a != records.ArrayHeader(None, (2, 3), np.dtype("<f4"), zooms=(1.0,))
