"""The registry of analysis steps: ``@register_analysis(name, ...)`` over a function.

The function takes its validated options and one keyword per port it reads, and returns a dict of its
outputs. All else is declared: the ports and their kinds, the outputs and the library functions used.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from spectramr.config.schemas.strictness import StrictSchema
from spectramr.data.analysis.kinds import get_kind

__all__ = [
    "ANALYSIS_STEPS",
    "AnalysisOptions",
    "AnalysisStepEntry",
    "Port",
    "get_analysis",
    "register_analysis",
]


class AnalysisOptions(BaseModel):
    """The options of a step, with the limits of the library, so that the plan refuses what it would.
    A default other than None is the library's own; None where the default is None means that the
    library decides."""

    #: The policy of StrictSchema by value: as a base it would put the options of a step too deep.
    model_config = ConfigDict(**StrictSchema.model_config, allow_inf_nan=False)

    def kw(self, *leave_out: str) -> dict[str, Any]:
        """The options as keywords of the library function, without those it decides itself."""
        out = {}
        for name, field in type(self).model_fields.items():
            value = getattr(self, name)
            if name not in leave_out and not (value is None and field.default is None):
                out[name] = value
        return out


@dataclass(frozen=True)
class Port:
    """One input of a step. Images of ports with the same ``grid`` name must share one grid."""

    name: str
    kinds: tuple[str, ...]
    many: bool = False
    optional: bool = False
    grid: str = ""


Writes = Mapping[str, str]
Rule = Callable[[Any, Set[str]], None]


@dataclass(frozen=True)
class AnalysisStepEntry:
    name: str
    run: Callable[..., Mapping[str, Any]]
    options: type[AnalysisOptions]
    ports: Mapping[str, Port]
    writes: Writes | Callable[[Any], Writes]
    uses: tuple[str, ...]
    needs_tr: str | None
    rule: Rule | None
    check: Callable[..., None] | None

    @property
    def about(self) -> str:
        return " ".join((self.run.__doc__ or "").split())

    def outputs(self, options: AnalysisOptions) -> dict[str, str]:
        """Output name to its kind, or to ``same:<port>``."""
        written = self.writes(options) if callable(self.writes) else self.writes
        return dict(written)  # ty: ignore[no-matching-overload]


ANALYSIS_STEPS: dict[str, AnalysisStepEntry] = {}


def _port(spec: str, kinds: str, grids: Mapping[str, str]) -> Port:
    name = spec.rstrip("?*")
    named = tuple(kinds.split("|"))
    for kind in named:
        get_kind(kind)
    return Port(name, named, "*" in spec, "?" in spec, grids.get(name, ""))


def register_analysis(
    name: str,
    *,
    options: type[AnalysisOptions] = AnalysisOptions,
    reads: Mapping[str, str],
    writes: Writes | Callable[[Any], Writes],
    uses: tuple[str, ...],
    grids: Mapping[str, str] | None = None,
    needs_tr: str | None = None,
    rule: Rule | None = None,
    check: Callable[..., None] | None = None,
) -> Callable[[Callable[..., Mapping[str, Any]]], Callable[..., Mapping[str, Any]]]:
    """Register a step; a name taken or an unknown kind raises.

    Args:
        reads: Port to its kinds (``"volume|series"``). ``name?`` may be left out, ``name*``
            takes several values.
        writes: Output to its kind, or ``same:<port>`` for the kind that port was given.
            A function of the options where they decide the outputs.
        uses: The ``<module>.<name>`` of ``spectramr_io`` that the step calls: one that the
            installed build lacks is reported before anything runs.
        grids: The ports whose images are on another grid, by a name for that grid.
        needs_tr: The port whose image must have a repetition time.
        rule: ``rule(options, ports)`` raises on options and given ports that do not go together,
            before a file is opened.
        check: ``check(options, given, counts)`` runs before the chain and raises on options that
            do not fit the inputs: ``given`` maps the ports that read a file to its value, for an
            image its ``Header``, and ``counts`` every port to its number of values.
    """

    def decorate(run: Callable[..., Mapping[str, Any]]) -> Callable[..., Mapping[str, Any]]:
        if name in ANALYSIS_STEPS:
            raise ValueError(f"analysis step {name!r} is already registered")
        ports = {p.name: p for p in (_port(k, v, grids or {}) for k, v in reads.items())}
        ANALYSIS_STEPS[name] = AnalysisStepEntry(
            name, run, options, ports, writes, uses, needs_tr, rule, check
        )
        return run

    return decorate


def get_analysis(name: str) -> AnalysisStepEntry:
    """The step ``name``; an unknown one raises, listing the known ones."""
    if name not in ANALYSIS_STEPS:
        raise ValueError(f"unknown analysis step {name!r}; known: {sorted(ANALYSIS_STEPS)}")
    return ANALYSIS_STEPS[name]
