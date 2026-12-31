"""What every step module starts from: the library, and the tensor of an optional image."""

from __future__ import annotations

from typing import Any

from spectramr.core.native_extension import extension_submodule

__all__ = ["data", "library"]


def library(module: str) -> Any:
    """``spectramr_io.<module>``."""
    return extension_submodule("spectramr analyse", module)


def data(image: Any) -> Any:
    return None if image is None else image.data
