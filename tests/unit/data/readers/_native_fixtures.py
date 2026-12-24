"""Native-test helpers: a call-counting proxy of the extension.

The synthetic TWIX, DICOM and ISMRMRD writers ship in the spectramr-io wheel as
``spectramr_io.testing``.
"""

from __future__ import annotations


class CountingExtension:
    """Wraps the extension module; counts each call by function name and forwards it."""

    def __init__(self, real) -> None:
        self._real = real
        self.calls: dict[str, int] = {}

    def __getattr__(self, name: str):
        fn = getattr(self._real, name)
        if not callable(fn):
            return fn

        def counted(*args, **kwargs):
            self.calls[name] = self.calls.get(name, 0) + 1
            return fn(*args, **kwargs)

        return counted


__all__ = ["CountingExtension"]
