"""The one place the tests reach pydicom: it writes the DICOM fixtures and is the oracle for the reader."""

import pytest

_REASON = (
    "pydicom is not installed; spectramr_io reads DICOM but cannot write it, so these tests need it"
)


def require_pydicom(module: str = "pydicom"):
    """``module`` (``pydicom`` or a submodule), or a skip."""
    return pytest.importorskip(module, reason=_REASON)


def pyd(module: str, *names: str):
    """The named attributes of a pydicom submodule, as a tuple, or a skip."""
    mod = require_pydicom(module)
    return tuple(getattr(mod, n) for n in names)
