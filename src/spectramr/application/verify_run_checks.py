"""The training-step rows of ``spectramr verify-run``: one declared fact against step 0.

Each function compares one kind of fact and returns rows; none decides what the run
does. The declared side comes from a ``FactView`` (``verify_run.py``), the observed
side from the trace as ``step0_trace.py`` writes it. Names are reconciled here, since
the trace records each side's own spelling (``g_l1`` against ``l1``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

__all__ = ["ABSENT", "Facts", "Row", "RunArtifactError", "Status", "term_key", "training_rows"]

ABSENT: Any = type("Absent", (), {"__repr__": lambda self: "ABSENT"})()


class RunArtifactError(ValueError):
    """The trace or provenance is present but not in a shape this tool can read."""


class Status(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNVERIFIED = "unverified"
    INFO = "info"
    SKIP = "skip"


@dataclass(frozen=True)
class Row:
    check: str
    subject: str
    declared: Any
    observed: Any
    status: Status
    source: str
    reason: str | None = None


class Facts(Protocol):
    def get(self, name: str) -> tuple[Any, str]: ...


_TRACE_STATUS = {"pass": Status.PASS, "fail": Status.FAIL, "unverified": Status.UNVERIFIED}
_RANK = {Status.FAIL: 0, Status.UNVERIFIED: 1, Status.PASS: 2}
#: Generator-side spellings only: a ``d_`` term is the critic's, not the declared ``l1``.
_PREFIXES = ("g_", "loss_", "train_")


def _missing(value: Any) -> bool:
    return value is ABSENT or value is None or (isinstance(value, dict) and "error" in value)


def _equal_row(check: str, declared: tuple[Any, str], observed: Any, why_absent: str) -> Row:
    value, source = declared
    if value is ABSENT:
        return Row(check, "", None, observed, Status.UNVERIFIED, "-", source)
    if _missing(value) or _missing(observed):
        return Row(check, "", value, observed, Status.UNVERIFIED, source, why_absent)
    status = Status.PASS if str(value) == str(observed) else Status.FAIL
    return Row(check, "", value, observed, status, source)


def _qual(value: Any) -> Any:
    return f"{value.__module__}.{value.__qualname__}" if isinstance(value, type) else value


def _expected_complex(domain: Any, interleaved: Any) -> bool | None:
    """Whether the declared domain fixes a complex dtype; None when the metadata cannot say."""
    if domain == "image":
        return False
    if domain in ("kspace", "complex_image") and isinstance(interleaved, bool):
        return not interleaved
    return None


def _structure_rows(facts: Facts, train: dict[str, Any], provenance: Any) -> list[Row]:
    output = train.get("generator_output") or {}
    declared_by_run = train.get("declared") or {}
    generator = (train.get("models") or {}).get("generator") or {}
    rows = [
        _equal_row(
            "strategy_class",
            facts.get("strategy_class"),
            train.get("strategy"),
            "declared strategy did not resolve",
        ),
    ]
    value, source = facts.get("model_class")
    rows.append(
        _equal_row(
            "model_class",
            (_qual(value), source),
            generator.get("class"),
            "no generator in the trace",
        )
    )

    domain, d_source = facts.get("output_domain")
    caps = declared_by_run.get("model_capabilities") or {}
    observed = output.get("observed_domain")
    if domain is ABSENT:
        rows.append(
            Row("output_domain", "generator", None, observed, Status.UNVERIFIED, "-", d_source)
        )
    else:
        want = _expected_complex(domain, caps.get("expects_real_imag_interleaved"))
        if want is None or observed is None:
            why = (
                f"generator output {output.get('status', 'absent')}: {output.get('reason')}"
                if observed is None
                else "the declared domain does not fix complex vs real"
            )
            rows.append(
                Row(
                    "output_domain", "generator", domain, observed, Status.UNVERIFIED, d_source, why
                )
            )
        else:
            ok = (observed == "complex") == want
            rows.append(
                Row(
                    "output_domain",
                    "generator",
                    domain,
                    observed,
                    Status.PASS if ok else Status.FAIL,
                    d_source,
                    None if ok else f"expected a {'complex' if want else 'real'} tensor",
                )
            )

    rank = facts.get("spatial_rank")
    if rank[0] is ABSENT and "spatial_rank" in declared_by_run:
        rank = (declared_by_run["spatial_rank"], "trace.declared")
    row = _equal_row(
        "spatial_rank",
        rank,
        output.get("spatial_rank"),
        output.get("spatial_rank_basis") or "output not observed",
    )
    rows.append(row)

    paradigm = facts.get("paradigm")
    if paradigm[0] is ABSENT and isinstance(provenance, dict) and "paradigm" in provenance:
        paradigm = (provenance["paradigm"], "provenance")
    rows.append(
        _equal_row(
            "paradigm", paradigm, declared_by_run.get("paradigm"), "paradigm unresolved on one side"
        )
    )
    return rows


def term_key(name: str) -> str:
    """One spelling for a loss term on either side: ``g_l1_loss`` and ``mse`` -> canonical."""
    from spectramr.models.losses.weights import canonical_loss_name

    key = name.lower()
    for prefix in _PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    key = key.removesuffix("_loss")
    return canonical_loss_name(key)


def _graded(entries: list[tuple[str, dict[str, Any]]]) -> tuple[Status, str | None]:
    stacked = [(n, e) for n, e in entries if "calls" in e] or entries
    worst = min(stacked, key=lambda item: _RANK[_trace_status(item[1])])
    return _trace_status(worst[1]), worst[1].get("reason")


def _trace_status(entry: dict[str, Any]) -> Status:
    try:
        return _TRACE_STATUS[entry.get("status")]
    except KeyError as exc:
        raise RunArtifactError(
            f"unknown loss-term status {entry.get('status')!r} in the trace"
        ) from exc


def _loss_rows(facts: Facts, train: dict[str, Any]) -> list[Row]:
    entries, source = facts.get("loss_entries")
    inline, _ = facts.get("loss_inline")
    terms = train.get("loss_terms") or {}
    observed: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for name, entry in terms.items():
        observed.setdefault(term_key(name), []).append((name, entry))
    if entries is ABSENT:
        return [Row("loss", "*", None, sorted(terms), Status.UNVERIFIED, "-", source)]
    declared: dict[str, tuple[str, str, Any]] = {}
    for lst, raw, canonical, _registered, folding in entries:
        declared.setdefault(term_key(canonical), (lst, raw, folding))
    allowed = set(declared) | {term_key(n) for n in (inline if inline is not ABSENT else ())}
    rows = []
    for key, (lst, raw, folding) in sorted(declared.items()):
        seen = observed.get(key)
        if not seen:
            why = f"declared on {lst}, absent from the trace"
            if folding is False:
                why += f" ({lst} is dropped by the strategy)"
            rows.append(Row("loss", key, raw, None, Status.FAIL, source, why))
            continue
        status, reason = _graded(seen)
        rows.append(Row("loss", key, raw, [n for n, _ in seen], status, source, reason))
    for key, seen in sorted(observed.items()):
        stacked = [(n, e) for n, e in seen if "calls" in e]
        if key in allowed or not stacked:
            continue
        weights = [w for _, e in stacked for w in e.get("weights") or ()]
        reaches = {m for _, e in stacked for m in e.get("reaches") or ()}
        names = [n for n, _ in stacked]
        if weights and not any(weights):
            why = "stacked at zero weight, not declared"
            rows.append(Row("loss", key, None, names, Status.INFO, "trace", why))
        elif reaches and "generator" not in reaches:
            why = f"critic-side term: reaches {sorted(reaches)}, not the generator"
            rows.append(Row("loss", key, None, names, Status.INFO, "trace", why))
        else:
            rows.append(Row("loss", key, None, names, Status.FAIL, "trace", "added: not declared"))
    return rows


def training_rows(facts: Facts, train: dict[str, Any], provenance: Any) -> list[Row]:
    """The first training iteration's rows: structure, then each loss term."""
    return [*_structure_rows(facts, train, provenance), *_loss_rows(facts, train)]
