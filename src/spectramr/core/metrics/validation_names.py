"""Which ``validation.scoring.compute`` names are legal: the one owner of that rule (#2819).

A name in that list is owned by exactly one of two producers. The metrics
registry computes it, or the strategy's own ``validation_step`` writes it. The
strategy declares the second kind in ``capabilities.emitted_metrics``, and
``val_loss`` is written by both default validation paths
(``ModelValidationMixin`` and ``MetricsMixin``) through ``validation_objective``.
A name neither producer owns is a column that never appears.

The training runtime (through ``validation_metric_set``) and the audit
(``ConfigHealthChecker.check_metric_names_are_registered``) both read this module,
and both refuse an unowned name: a declared metric that nothing computes is never
dropped silently, whether or not the strategy has declared an emitted set.

The strategy is passed in as its emitted set, so this module stays in ``core``
and never imports a strategy.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

__all__ = [
    "UNIVERSAL_VALIDATION_KEYS",
    "is_emitted",
    "partition_validation_compute",
    "refuse_repeated_metrics",
    "selected_validation_metrics",
]

#: Written by both default validation paths without a declaration.
UNIVERSAL_VALIDATION_KEYS: frozenset[str] = frozenset({"loss", "val_loss"})


def is_emitted(name: str, emitted: Iterable[str], *, universal: Iterable[str]) -> bool:
    """True when the strategy's validation path writes ``name`` itself.

    ``universal`` is the undeclared set that path writes: ``UNIVERSAL_VALIDATION_KEYS``
    or empty. It has no default so no caller inherits an exemption its path does
    not earn. Only the ``val_`` prefix is normalised. A cascade suffix such as
    ``_4x`` is not stripped: the metrics computer is handed the name verbatim, so
    ``psnr_4x`` is not ``psnr`` here.
    """
    owned = frozenset(emitted) | frozenset(universal)
    candidates = {name, f"val_{name}", name.removeprefix("val_")}
    return bool(candidates & owned)


def partition_validation_compute(
    declared: Iterable[str],
    emitted: Iterable[str],
    is_registered: Callable[[str], bool],
    *,
    universal: Iterable[str],
) -> tuple[list[str], list[str]]:
    """Split declared names into ``(registry_names, unowned)``.

    ``registry_names`` are the names the metrics computer builds; emitted names
    are dropped from it because the strategy produces them. ``unowned`` are the
    names no producer owns, in declaration order.
    """
    emitted_set = frozenset(emitted)
    universal_set = frozenset(universal)
    registry_names: list[str] = []
    unowned: list[str] = []
    for raw in declared:
        name = str(raw)
        if is_registered(name):
            registry_names.append(name)
        elif not is_emitted(name, emitted_set, universal=universal_set):
            unowned.append(name)
    return registry_names, unowned


def selected_validation_metrics(
    declared: Iterable[str],
    emitted: Iterable[str],
    is_registered: Callable[[str], bool],
    *,
    universal: Iterable[str],
    canonical: Callable[[str], str],
) -> list[str]:
    """The registry names the computer builds from a declared list, or a raise.

    Raises:
        ValueError: a declared name no producer owns (it would never be computed), or
            two registry names that are one metric (``psnr`` and ``PSNR`` would be two
            columns of one measurement).
    """
    declared = list(declared)
    registry_names, unowned = partition_validation_compute(
        declared, emitted, is_registered, universal=universal
    )
    if unowned:
        raise ValueError(
            f"validation.scoring.compute names {sorted(unowned)}, which no registered "
            f"metric and no emitted key of the strategy ({sorted(frozenset(emitted))}) owns: "
            "they would never be computed. Fix the name, register the metric, or declare "
            "it in the strategy's capabilities.emitted_metrics."
        )
    refuse_repeated_metrics(registry_names, canonical, "validation.scoring.compute")
    return registry_names


def refuse_repeated_metrics(names: list[str], canonical: Callable[[str], str], where: str) -> None:
    seen: dict[str, str] = {}
    for name in names:
        key = canonical(name)
        if key in seen:
            raise ValueError(
                f"{where} names {seen[key]!r} and {name!r}, one metric under two spellings: "
                "it would be measured and reported twice. Declare it once."
            )
        seen[key] = name
