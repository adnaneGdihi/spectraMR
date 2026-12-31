"""The one import of the required ``spectramr_io`` extension.

spectramr-io is a required dependency: a failed import raises here, at the first import of
this module, and never degrades to a Python backend. The selectors still choose between a Python
and a Rust backend; this module alone imports the extension, so "is it installed" has one answer.
Accessors read :data:`spectramr_io` at call time, so patching this attribute swaps the
extension for every selector.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping
from importlib.metadata import PackageNotFoundError, distribution, version
from types import ModuleType
from typing import Any

from spectramr.core.quantile import _torch_ranks_in_input_dtype

logger = logging.getLogger(__name__)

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


def installed_solvers() -> str:
    """The installed library as a refusal names it. Builds share a version, so the count is told."""
    from spectramr_io import __version__, solvers

    return f"spectramr_io {__version__} ({len(solvers.list_solvers())} solvers)"


def solver_row(method: object) -> dict[str, Any]:
    """The library's row of the solver ``method``; a ValueError starting with its name otherwise."""
    from spectramr_io import solvers

    known = solvers.list_solvers()
    if not isinstance(method, str) or method not in known:
        raise ValueError(
            f"{method!r} is not in the installed {installed_solvers()}; a method newer than this "
            f"build needs a newer one. It has {known}."
        )
    return solvers.solver_meta(method)


def refuse_unknown_parameters(row: Mapping[str, Any], params: Iterable[str]) -> None:
    """Raise on a name the solver of ``row`` does not take."""
    if unknown := sorted(set(params) - set(row["parameters"])):
        raise ValueError(
            f"{row['name']}: unknown parameter(s) {unknown}; it takes {sorted(row['parameters'])}."
        )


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


def extension_build() -> dict[str, str] | None:
    """What tells two builds of one version apart, or None without distribution metadata.

    ``commit`` is there for an install from git; ``files_sha256`` hashes the checksums that the
    wheel lists for the package's own files, so one wheel gives one value wherever it is installed.
    """
    try:
        dist = distribution("spectramr-io")
    except PackageNotFoundError:
        return None
    build = {}
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    if commit := origin.get("vcs_info", {}).get("commit_id"):
        build["commit"] = commit
    record = (dist.read_text("RECORD") or "").splitlines()
    if files := sorted(r for r in record if r.startswith("spectramr_io/") and ".pyc," not in r):
        build["files_sha256"] = hashlib.sha256("\n".join(files).encode()).hexdigest()
    return build or None


def extension_identity() -> str | None:
    """The commit of the installed library, or for a wheel the checksum of its files. Builds of one version
    may compute other data, so what must not go on with another build compares this. None, with a warning,
    where the installation tells neither."""
    build = extension_build() or {}
    if (found := build.get("commit") or build.get("files_sha256")) is None:
        logger.warning(
            "the installed spectramr_io names neither its commit nor its files: a resumed run cannot tell "
            "whether the library changed"
        )
    return found


__all__ = [
    "extension_build",
    "extension_for",
    "extension_identity",
    "extension_submodule",
    "extension_version",
    "installed_solvers",
    "native_module",
    "op",
    "refuse_unknown_parameters",
    "require_symbols",
    "solver_row",
    "spectramr_io",
]
