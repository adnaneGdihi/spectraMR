"""The one import of the required ``spectramr_io`` extension.

spectramr-io is a required dependency: a failed import raises here, at the first import of
this module, and never degrades to a Python backend. The selectors still choose between a Python
and a Rust backend; this module alone imports the extension, so "is it installed" has one answer.
Accessors read :data:`spectramr_io` at call time, so patching this attribute swaps the
extension for every selector.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from importlib.metadata import PackageNotFoundError, version
from types import ModuleType
from typing import Any

from spectramr.core.quantile import _torch_ranks_in_input_dtype

try:
    _extension = importlib.import_module("spectramr_io")
except ImportError as exc:
    raise ImportError(
        "spectramr-io is a required dependency and could not be imported "
        f"({exc}); install the wheel with `pip install spectramr-io`"
    ) from exc
#: Rebindable so a test can model an extension that lacks a symbol; production never sets it to None.
spectramr_io: ModuleType | None = _extension

# The Rust quantile ranks as the installed torch does (2.14 ranks in float64, <= 2.13 in dtype).
_extension.set_quantile_rank_rule(_torch_ranks_in_input_dtype())


def _build_hint(unset: str | None) -> str:
    return "`pip install spectramr-io`" + (f" or unset {unset}" if unset else "")


def extension_for(
    user: str, symbols: Iterable[str] = (), *, unset: str | None = None
) -> ModuleType:
    """The extension ``user`` needs, or ImportError naming it and any ``symbols`` the build lacks.

    ``unset`` is the selector variable that would route ``user`` back to Python, if one does.
    """
    module = spectramr_io
    if module is None:
        raise ImportError(
            f"{user} but spectramr_io is not importable; build it with {_build_hint(unset)}"
        )
    missing = sorted(name for name in symbols if not hasattr(module, name))
    if missing:
        raise ImportError(
            f"{user} but the installed spectramr_io ({getattr(module, '__file__', module)}) "
            f"lacks {missing}; rebuild it with {_build_hint(unset)}"
        )
    return module


def extension_submodule(
    user: str, name: str, symbols: Iterable[str] = (), *, unset: str | None = None
) -> ModuleType:
    """Submodule ``name`` of the extension (its package does not re-export it).

    ``symbols`` are checked on the submodule itself. Raises as :func:`extension_for` does, and
    also when the build lacks the submodule or any of its symbols.
    """
    ext = extension_for(user, unset=unset)
    qualified = f"{ext.__name__}.{name}"
    try:
        module = importlib.import_module(qualified)
    except ModuleNotFoundError as exc:
        if exc.name != qualified:
            raise
        raise ImportError(
            f"{user} but the installed spectramr_io ({getattr(ext, '__file__', ext)}) "
            f"lacks the {name!r} submodule; rebuild it with {_build_hint(unset)}"
        ) from exc
    missing = sorted(sym for sym in symbols if not hasattr(module, sym))
    if missing:
        raise ImportError(
            f"{user} but the installed {qualified} ({getattr(module, '__file__', module)}) "
            f"lacks {missing}; rebuild it with {_build_hint(unset)}"
        )
    return module


def op(user: str) -> Callable[..., Any]:
    """``spectramr_io.dispatch.op`` for ``user``, checked now and looked up again on each call.

    Raises as :func:`extension_submodule` does, naming ``user``, when the build lacks it; the
    per-call lookup keeps a patched ``dispatch.op`` visible to every caller.
    """
    dispatch = extension_submodule(user, "dispatch", ("op",))

    def call(*args: Any, **kwargs: Any) -> Any:
        return dispatch.op(*args, **kwargs)

    return call


def require_symbols(env_var: str, value: str, symbols: Iterable[str]) -> None:
    """Raise when the installed extension lacks any of ``symbols`` (a build older than the code)."""
    extension_for(f"{env_var}={value}", symbols, unset=env_var)


def native_module(env_var: str, value: str) -> ModuleType:
    """The extension module, or ImportError naming the selector that asked for it."""
    return extension_for(f"{env_var}={value}", unset=env_var)


def extension_version() -> str | None:
    try:
        return version("spectramr-io")
    except PackageNotFoundError:
        return None


__all__ = [
    "extension_for",
    "extension_submodule",
    "extension_version",
    "native_module",
    "op",
    "require_symbols",
    "spectramr_io",
]
