"""Back-compat names for :mod:`spectramr.domain.exceptions`.

Aliases, not a second hierarchy: an ``except`` written against either module
catches a raise from the other.
"""

from spectramr.domain.exceptions import ConfigurationError, SpectraMRError

SPECTRAMRError = SpectraMRError

__all__ = ["BufferAllocationError", "ConfigurationError", "SPECTRAMRError"]


class BufferAllocationError(SpectraMRError):
    """Raised when tensor buffer allocation fails."""
