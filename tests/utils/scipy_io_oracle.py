"""The one place the tests reach scipy.io: it writes the MATLAB v5 fixtures, which spectramr_io only reads."""

import pytest


def require_scipy_io():
    """``scipy.io``, or a skip."""
    return pytest.importorskip(
        "scipy.io", reason="scipy is not installed; spectramr_io reads MAT v5 but cannot write it"
    )
