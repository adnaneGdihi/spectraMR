"""The one place the tests reach SimpleITK: the oracle for registration, resampling and the non-NIfTI readers."""

import pytest

_REASON = "SimpleITK is not importable here; spectramr_io has no registration or B-spline, so these tests need it"


def require_sitk():
    """The SimpleITK module, or a skip; any import failure counts as absent."""
    try:
        import SimpleITK
    except Exception as err:
        pytest.skip(f"{_REASON} ({type(err).__name__})", allow_module_level=True)
    return SimpleITK
