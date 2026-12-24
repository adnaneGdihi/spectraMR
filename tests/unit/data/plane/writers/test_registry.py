"""The writer registry: one encoder per format Rust lists, and no other format."""

import pytest

pytest.importorskip("spectramr_io")

from spectramr.data.plane._native import native
from spectramr.data.plane.writers import encoders, registry  # noqa: F401  (registers the encoders)
from spectramr.data.plane.writers.registry import register_writer, writer_formats


def test_every_listed_format_has_one_encoder_and_no_other_is_registered():
    assert set(writer_formats()) == set(native.plane_table()["writer"])


def test_a_format_rust_does_not_list_is_refused(monkeypatch):
    monkeypatch.setattr(registry, "_ENCODERS", {})
    with pytest.raises(ValueError, match="'tiff' is not one Rust lists"):
        register_writer("tiff")(lambda path, payload, *, atomic: None)
