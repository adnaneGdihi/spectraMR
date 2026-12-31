"""The library refuses a value under the name of its setting."""

import pytest

pytest.importorskip("spectramr_io.scanner_errors")

from spectramr.config.schemas.data.scanner_twin_ask import ask


def test_a_refusal_names_the_setting():
    names = ("ScannerErrors",)
    assert ask("k", "scanner_errors", names, lambda m: m.ScannerErrors()).slice_profile == "uniform"
    with pytest.raises(ValueError, match="k: unknown slice_profile"):
        ask("k", "scanner_errors", names, lambda m: m.ScannerErrors(slice_profile="none"))
