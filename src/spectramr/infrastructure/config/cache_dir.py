"""Eager creation of one cache directory, failing with the knob that owns it named."""

from __future__ import annotations

from pathlib import Path

#: Example path used in remedies. ``/tmp`` because it is node-local everywhere
#: (Triton's cache must stay off NFS -- DeepSpeed hangs at rank exit otherwise);
#: ``$USER`` because ``/tmp`` is sticky and shared, so a bare ``/tmp/<name>``
#: belongs to whoever created it first.
_EXAMPLE_ROOT = '"/tmp/$USER/spectramr_cache"'


class CacheDirectoryError(OSError):
    """A cache directory could not be created, with the knob that owns it named.

    Subclasses ``OSError`` so callers already catching ``OSError`` keep working.
    """


def _create_cache_dir(var: str, value: str, *, framework_value: str | None) -> None:
    """Create one cache directory, or raise saying which knob to change.

    Created **eagerly** so a denied path fails here, naming the directory,
    rather than inside a third-party import that reports only
    ``PermissionError(13, 'Permission denied')``. Naming the path was already
    true; what the message adds are the two facts that decide what to *do*:
    who chose the value -- the framework (derived from ``cache_root``) or an
    inherited variable kept by the ``setdefault`` carve-out -- and which knob
    moves it, since only ``SPECTRAMR_CACHE_ROOT`` (whole block) and
    ``TRITON_CACHE_DIR`` (Triton alone) are settable from a job script while
    the other four are overwritten (:data:`_CACHE_ENV_LAYOUT`). A 4-rank job
    died on ``Permission denied: '/triton_cache'`` with neither fact available
    -- a path this module cannot compute, so the obvious reading ("the
    framework put my cache at ``/``") was wrong.

    Args:
        var: Environment variable naming the directory.
        value: The path now in effect for ``var``.
        framework_value: What this module *would* have chosen, or ``None`` when
            it is not a member of the cache block (the root itself). When it
            differs from ``value``, the value was inherited from the
            environment and the remedy is a different one.

    Raises:
        CacheDirectoryError: The directory does not exist and cannot be created.
    """
    try:
        Path(value).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if framework_value is None:
            # ``var`` names the source that produced the root, not a variable
            # whose value is this path -- two of the three are not even env vars.
            raise CacheDirectoryError(
                f"Cannot create the cache root {value!r} (resolved from {var}): "
                f"{exc.strerror or exc}.\n"
                "Every other cache directory hangs off this one, so nothing else "
                "was attempted.\n"
                "Point the cache root somewhere writable:\n"
                f"    export SPECTRAMR_CACHE_ROOT={_EXAMPLE_ROOT}"
            ) from exc
        if value != framework_value:
            provenance = (
                f"{var} was INHERITED from the environment -- it is the one cache "
                "variable applied with setdefault rather than assignment (DeepSpeed "
                "asks operators to point Triton at a non-NFS path), so this value "
                "was NOT chosen by the framework."
            )
            remedy = (
                f"Either unset {var} to use the framework's own path "
                f"({framework_value}), or export it somewhere writable:\n"
                f'    export {var}="/tmp/$USER/triton_cache"\n'
                "A value whose first component is empty (e.g. '/triton_cache') is "
                'usually an unset ${PREFIX} in "${PREFIX}/triton_cache".'
            )
        else:
            provenance = (
                f"{var} is the framework's own path under the resolved cache "
                "root -- nothing in the environment overrode it."
            )
            remedy = (
                "Point the whole cache block somewhere writable. "
                "SPECTRAMR_CACHE_ROOT is the control point: exporting any member "
                "other than TRITON_CACHE_DIR is overwritten from the root.\n"
                f"    export SPECTRAMR_CACHE_ROOT={_EXAMPLE_ROOT}"
            )
        raise CacheDirectoryError(
            f"Cannot create the cache directory {value!r} for {var}: "
            f"{exc.strerror or exc}.\n{provenance}\n{remedy}"
        ) from exc
