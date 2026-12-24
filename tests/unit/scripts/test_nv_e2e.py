"""The e2e writer's batch digest and batch size on synthetic batches."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

NV = Path(__file__).resolve().parents[3] / "scripts" / "cluster" / "native_validation"
sys.path.insert(0, str(NV))
import nv_e2e as E  # noqa: E402


def _digest(batch):
    import hashlib

    h = hashlib.sha256()
    E._digest(batch, h)
    return h.hexdigest()


def test_identical_batches_hash_equal_and_a_changed_value_does_not():
    batch = {"img": np.arange(8, dtype=np.float32).reshape(2, 4), "name": ["a", "b"]}
    assert _digest(batch) == _digest({"name": ["a", "b"], "img": batch["img"].copy()})
    other = {"img": batch["img"] + 1, "name": ["a", "b"]}
    assert _digest(batch) != _digest(other)


def test_dtype_is_part_of_the_digest():
    a = np.zeros(4, dtype=np.float32)
    assert _digest(a) != _digest(a.astype(np.float64))


def test_batch_size_is_the_leading_dimension_of_the_first_tensor():
    assert E._batch_size({"x": np.zeros((5, 3)), "y": np.zeros((5,))}) == 5
    assert E._batch_size((np.zeros((7, 2)),)) == 7
    assert E._batch_size({"scalar": 3}) == 1


def test_a_string_leaf_that_differs_between_backends_does_not_change_the_digest():
    img = np.arange(4, dtype=np.float32)
    assert _digest({"img": img, "path": "/a"}) == _digest({"img": img.copy(), "path": "/b"})


def test_the_key_path_of_an_array_is_part_of_the_digest():
    img = np.arange(4, dtype=np.float32)
    assert _digest({"img": img}) != _digest({"seg": img.copy()})


def test_routes_stamps_the_native_facade(monkeypatch):
    from spectramr.data.readers import reader_backend

    monkeypatch.setattr(reader_backend.native_extension, "extension_version", lambda: "test")
    assert E._routes()["reader_backend"] == "native"


def test_signature_lists_path_dtype_and_shape_in_walk_order_and_skips_metadata():
    import torch

    batch = {"seg": torch.zeros(2, 3, dtype=torch.int64), "img": np.zeros((2, 4), np.float32)}
    batch["id"] = "a"
    assert E._signature(batch) == ["/img|float32|(2, 4)", "/seg|int64|(2, 3)"]


def test_signature_ignores_values_but_not_dtype_or_shape():
    a = {"img": np.zeros((2, 4), np.float32)}
    assert E._signature(a) == E._signature({"img": np.ones((2, 4), np.float32)})
    assert E._signature(a) != E._signature({"img": np.zeros((2, 4), np.float64)})
    assert E._signature(a) != E._signature({"img": np.zeros((2, 5), np.float32)})
