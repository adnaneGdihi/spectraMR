"""Keyword-acceptance probe split out of the plotters package."""

from __future__ import annotations

from spectramr.infrastructure.reporting.plotters._signature import _accepts


def test_a_named_parameter_is_accepted():
    def fn(df, out_path, dpi=100):
        return None

    assert _accepts(fn, "dpi")
    assert not _accepts(fn, "formats")


def test_var_keyword_accepts_anything():
    def fn(df, out_path, **kwargs):
        return None

    assert _accepts(fn, "anything")
