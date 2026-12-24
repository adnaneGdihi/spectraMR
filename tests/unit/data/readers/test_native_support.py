"""The shared helpers live in ``native_support`` and stay reachable from ``native``."""

import numpy as np
import torch

from spectramr.data.readers import native, native_support


def test_the_adapters_use_the_support_helpers() -> None:
    names = ("_RAW16", "_attrs", "_call", "_decode", "_index", "_native", "_record")
    for name in (*names, "_simpleitk_layout"):
        assert getattr(native, name) is getattr(native_support, name)


def test_decode_calls_into_with_the_buffer_only_when_one_is_given(tmp_path) -> None:
    (tmp_path / "f").write_bytes(b"")
    calls = []

    def read(path, *args):
        calls.append(("read", args))
        return np.zeros(2), {"k": 1}

    def into(path, buf, *args):
        calls.append(("into", type(buf), args))
        return {"k": 2}

    assert native_support._decode(tmp_path / "f", None, read, into, 7)[1] == {"k": 1}
    assert native_support._decode(tmp_path / "f", torch.zeros(2), read, into, 7) == (None, {"k": 2})
    assert calls == [("read", (7,)), ("into", np.ndarray, (7,))]


def test_a_z_first_index_becomes_the_file_order_index() -> None:
    planes, window = slice(0, 2), slice(1, 4)
    assert native_support._file_order(None) is None
    assert native_support._file_order((3,)) == (Ellipsis, 3)
    assert native_support._file_order((planes, window)) == (Ellipsis, window, planes)
    assert native_support._file_order((planes, Ellipsis, 1)) == (1, Ellipsis, planes)


def test_axis_order_marks_the_axes_that_are_not_spatial() -> None:
    def order(shape, axes=None, spacing=None):
        meta = {"shape_on_disk": shape, "affine_axes": axes, "spacing": spacing}
        return native_support._axis_order(meta)

    assert order((6, 5, 4), (0, 1, 2)) == "zyx"
    assert order((6, 5, 4, 7), (0, 1, 2)) == "?zyx"
    assert order((3, 6, 5), None, (None, 1.0, 1.0)) == "yx?"
    assert order((6, 5, 4)) == "zyx"
