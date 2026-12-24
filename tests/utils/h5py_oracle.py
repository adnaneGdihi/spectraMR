"""The one place the tests reach h5py: the oracle the native HDF5 reader and writer are compared with.

It also covers what spectramr_io cannot write: SWMR, variable-length and compound types, group attributes, empty groups and links.
"""

import pytest

_REASON = "h5py is not installed; the tests that compare with it as the oracle need it"


class _LazyH5py:
    """``h5py``, resolved on first attribute access so only the tests that use it skip."""

    def module(self):
        """The module itself, for ``patch.object``."""
        return pytest.importorskip("h5py", reason=_REASON)

    def __getattr__(self, name):
        return getattr(pytest.importorskip("h5py", reason=_REASON), name)

    def __setattr__(self, name, value):
        setattr(pytest.importorskip("h5py", reason=_REASON), name, value)

    def __delattr__(self, name):
        delattr(pytest.importorskip("h5py", reason=_REASON), name)


h5py = _LazyH5py()
