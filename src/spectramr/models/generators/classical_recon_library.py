"""The installed ``spectramr_io.solvers``: a method's row, and its parameters checked and resolved."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.core.native_extension import solver_row
from spectramr.models.generators import classical_recon_noncartesian as samples
from spectramr.models.generators.classical_recon_inputs import plane_inputs, schema_parameters
from spectramr.models.generators.classical_recon_outputs import refuse_undeliverable

solvers: Any = None
try:
    import spectramr_io
    from spectramr_io import solvers

    HAVE_SOLVERS = True
except ImportError:
    HAVE_SOLVERS = False

__all__ = ["HAVE_SOLVERS", "library_version", "resolved_parameters", "solver_meta", "solvers"]

_ABSENT = "the installed spectramr_io has no `solvers` module; install a build that ships it."


def library_version() -> str:
    """The version of the installed ``spectramr_io``."""
    return spectramr_io.__version__


def solver_meta(method: object) -> dict[str, Any]:
    """The ``spectramr_io`` description of ``method``; raises on an unknown one."""
    if not HAVE_SOLVERS:
        raise ImportError(f"classical_recon: {_ABSENT}")
    try:
        return solver_row(method)
    except ValueError as exc:
        raise ValueError(
            f"classical_recon: unknown method {exc} Set model.model_kwargs.method to one of them."
        ) from exc


def resolved_parameters(
    meta: Mapping[str, Any], params: Mapping[str, Any], weighted: bool = False
) -> dict[str, Any]:
    """Every parameter of the method of ``meta``, resolved; raises on a bad one."""
    refuse_undeliverable(meta, params)
    # By name against the row first: ``check`` would also take its call options.
    declared = schema_parameters(meta, params)
    if meta["coupled"]:
        # A shape check would need the axis length, which only the data knows.
        return declared
    inputs = (
        samples.check_inputs(weighted) if samples.off_grid(meta) else plane_inputs(meta, params)
    )
    return solvers.check(meta["name"], **inputs, **params)["parameters"]
