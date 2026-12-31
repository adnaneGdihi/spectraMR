"""One file per session item, every dataset with its units and description."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from spectramr.data.plane.writers.session_export import SessionOutputWriter


def test_fields_units_and_provenance_are_read_back_and_a_name_is_written_once(tmp_path):
    writer = SessionOutputWriter(tmp_path / "out", {"weights": "final"})
    fields = {"t1_ms": (np.ones((1, 4, 4), np.float32) * 800, "ms", "T1")}
    writer.add("item_0", fields, {"scale": 2.0})
    with h5py.File(tmp_path / "out" / "item_0.h5") as f:
        assert f["t1_ms"][()].mean() == 800
        assert f["t1_ms"].attrs["units"] == "ms"
        assert f["t1_ms"].attrs["description"] == "T1"
        assert f.attrs["weights"] == "final" and f.attrs["scale"] == 2.0
    with pytest.raises(ValueError, match="already written"):
        writer.add("item_0", fields, {})
