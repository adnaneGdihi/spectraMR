"""The one place the tests reach nibabel: the oracle the native NIfTI reader and writer are compared with."""

import pytest

_REASON = "nibabel is not installed; the tests that compare with it as the oracle need it"


class _LazyNibabel:
    """``nibabel``, resolved on first attribute access so only the tests that use it skip."""

    def module(self):
        """The module itself, for ``patch.object``."""
        return pytest.importorskip("nibabel", reason=_REASON)

    def __getattr__(self, name):
        return getattr(pytest.importorskip("nibabel", reason=_REASON), name)


nib = _LazyNibabel()
