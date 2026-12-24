"""The one place the tests reach Pillow: palette PNGs and the encoders' comparison oracle."""

import pytest

_REASON = "Pillow is not installed; spectramr_io writes no palette PNG, so these tests need it as the oracle"


class _LazyImage:
    """``PIL.Image``, resolved on first attribute access so only the tests that use it skip."""

    def __getattr__(self, name):
        return getattr(pytest.importorskip("PIL.Image", reason=_REASON), name)


Image = _LazyImage()
