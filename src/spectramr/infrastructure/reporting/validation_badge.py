r"""Validation badge — clinical-pilot-eligibility gate (ULF-PR-26 / V.3).

Emits a single JSON document whose ``eligible`` flag is the audit
gate that ``validation_badge_gates_complete`` consults. Each gate
returns a pass/fail bool and a descriptor; the badge is *only*
``eligible`` if every required gate passes.

Implements ``TODO/backlog_ulf_radiologist_acceptance_roadmap.md`` §V.3.

Design
------
The badge is intentionally schema-light: each gate is a free-text
identifier mapping to a ``GateResult`` record. The audit consults
``required_gates`` to know which keys must be present, so adding a
new gate is purely additive — no breaking change to existing badges.

Required gates (from the plan)
------------------------------
- ``iqm`` — image-quality metric thresholds met
- ``downstream`` — downstream-task evaluation passed
- ``hallucination`` — calibrated hallucination FPR within bound
- ``conformal_coverage`` — empirical coverage ≥ ``1 - α``
- ``pathology_recall`` — recall certificate certified for every class
- ``pac_bayes`` — non-vacuous PAC-Bayes generalisation bound

The orchestrator may run extra gates; only the six above are *required*
for clinical-pilot eligibility.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

# The exact set the audit hook checks for.
DEFAULT_REQUIRED_GATES: tuple[str, ...] = (
    "iqm",
    "downstream",
    "hallucination",
    "conformal_coverage",
    "pathology_recall",
    "pac_bayes",
)


# Certificate letter -> the required gate its artefact feeds.
_CERTIFICATE_GATES: dict[str, str] = {
    "r1_cdfc": "conformal_coverage",
    "r2_chd": "hallucination",
    "r4_prc": "pathology_recall",
    "r5_pac_bayes": "pac_bayes",
}


# Calibration operation name -> certificate letter (the manifest keys its certificates by operation).
_OPERATION_LETTERS: dict[str, str] = {
    "r1_conformal": "r1_cdfc",
    "r2_chd": "r2_chd",
    "pathology_recall": "r4_prc",
    "pac_bayes": "r5_pac_bayes",
}

#: The gates some certificate feeds, i.e. the ones a badge can ever pass.
PRODUCIBLE_GATES: tuple[str, ...] = tuple(sorted(set(_CERTIFICATE_GATES.values())))


def require_producible_gates(required: Sequence[str]) -> None:
    """Raise for a required gate no certificate feeds: it would be a constant ``eligible=False``."""
    unfed = sorted(set(required) - set(_CERTIFICATE_GATES.values()))
    if unfed:
        raise ValueError(
            f"validation badge gates {unfed} are fed by no certificate "
            f"({sorted(_CERTIFICATE_GATES)}), so the badge could never be eligible; "
            "declare only gates a certificate produces."
        )


def _gate_from_artefact(letter: str, path: str) -> GateResult:
    """Map one upstream certificate JSON to its gate.

    A missing, unreadable or malformed artefact fails the gate rather than raising.
    """
    artefact = Path(path)
    if not artefact.is_file():
        return GateResult(passed=False, details=f"{letter}: artefact missing at {path}")
    try:
        data = json.loads(artefact.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return GateResult(passed=False, details=f"{letter}: unreadable artefact ({exc})")
    try:
        return _EVALUATE[letter](letter, data)
    except (KeyError, TypeError, ValueError) as exc:
        return GateResult(passed=False, details=f"{letter}: malformed artefact ({exc!r})")


def _coverage_gate(letter: str, data: dict) -> GateResult:
    coverage = data.get("empirical_coverage")
    target = 1.0 - float(data["alpha"])
    return GateResult(
        passed=coverage is not None and float(coverage) >= target,
        details=f"{letter}: empirical coverage {coverage} vs target {target:.3f}",
        threshold=target,
        observed=None if coverage is None else float(coverage),
    )


def _hallucination_gate(letter: str, data: dict) -> GateResult:
    tight = bool(data.get("bound_is_tight", False))
    fpr = data.get("empirical_fpr")
    return GateResult(
        passed=tight and fpr is not None and float(fpr) <= float(data["beta"]),
        details=f"{letter}: empirical FPR {fpr}, DKW bound tight={tight}",
        threshold=float(data["beta"]),
        observed=None if fpr is None else float(fpr),
    )


#: Gate verdict per certificate letter, from its parsed payload.
_EVALUATE: dict[str, Callable[[str, dict], GateResult]] = {
    "r1_cdfc": _coverage_gate,
    "r2_chd": _hallucination_gate,
    "r4_prc": lambda letter, data: GateResult(
        passed=bool(data.get("is_certified", False)),
        details=f"{letter}: certified={data.get('is_certified')}",
    ),
    "r5_pac_bayes": lambda letter, data: GateResult(
        passed=bool(data.get("is_non_vacuous", False)),
        details=f"{letter}: non-vacuous={data.get('is_non_vacuous')}, bound={data.get('bound')}",
    ),
}


@dataclass(frozen=True)
class GateResult:
    """Per-gate result.

    Attributes:
        passed: ``True`` iff the gate cleared its threshold.
        details: Human-readable description (the raw certificate /
            bound / metric value, formatted for the JSON dump).
        threshold: Optional numeric threshold the gate evaluated against.
        observed: Optional observed value.
    """

    passed: bool
    details: str
    threshold: float | None = None
    observed: float | None = None

    def to_dict(self) -> dict:
        """JSON-friendly serialisation."""
        return asdict(self)


@dataclass(frozen=True)
class ValidationBadge:
    """The single JSON document gating clinical-pilot eligibility.

    Attributes:
        gates: Mapping ``gate_name → GateResult``.
        required_gates: Tuple of required gate names. The badge is
            ``eligible`` iff every required gate is present and passes.
        eligible: Final eligibility flag (computed at construction).
        missing_gates: Required gates absent from ``gates``.
        failed_gates: Required gates present but with ``passed = False``.
    """

    gates: dict[str, GateResult]
    required_gates: tuple[str, ...] = field(default_factory=lambda: DEFAULT_REQUIRED_GATES)
    eligible: bool = False
    missing_gates: tuple[str, ...] = ()
    failed_gates: tuple[str, ...] = ()

    @classmethod
    def from_gates(
        cls,
        gates: dict[str, GateResult],
        required_gates: Sequence[str] | None = None,
    ) -> ValidationBadge:
        """Construct a badge, computing ``eligible`` / ``missing`` / ``failed``."""
        req = tuple(required_gates) if required_gates is not None else DEFAULT_REQUIRED_GATES
        if not isinstance(gates, dict):
            raise TypeError("gates must be a dict[str, GateResult]")
        for name, result in gates.items():
            if not isinstance(result, GateResult):
                raise TypeError(
                    f"gates[{name!r}] must be a GateResult; got {type(result).__name__}"
                )
        missing = tuple(g for g in req if g not in gates)
        failed = tuple(g for g in req if g in gates and not gates[g].passed)
        eligible = not missing and not failed
        return cls(
            gates=gates,
            required_gates=req,
            eligible=eligible,
            missing_gates=missing,
            failed_gates=failed,
        )

    @classmethod
    def from_certificate_paths(
        cls,
        upstream: Mapping[str, str],
        required_gates: Sequence[str] | None = None,
    ) -> ValidationBadge:
        """Build the badge from upstream certificate JSONs, failing closed.

        ``upstream`` maps a certificate letter (``r1_cdfc``, ``r2_chd``, ``r4_prc``,
        ``r5_pac_bayes``) to its artefact path. A required gate with no artefact, an
        unreadable artefact, or no certificate that feeds it is recorded as failed,
        never skipped.
        """
        req = tuple(required_gates) if required_gates is not None else DEFAULT_REQUIRED_GATES
        gates: dict[str, GateResult] = {}
        for letter, path in upstream.items():
            gate = _CERTIFICATE_GATES.get(letter)
            if gate is None:
                raise ValueError(
                    f"unknown certificate letter {letter!r}; expected one of "
                    f"{sorted(_CERTIFICATE_GATES)}."
                )
            gates[gate] = _gate_from_artefact(letter, path)
        for gate in req:
            if gate not in gates:
                gates[gate] = GateResult(
                    passed=False,
                    details=f"no certificate artefact feeds gate {gate!r}",
                )
        return cls.from_gates(gates, required_gates=req)

    @classmethod
    def from_manifest_certificates(
        cls,
        certificates: Mapping[str, Mapping],
        required_gates: Sequence[str] | None = None,
    ) -> ValidationBadge:
        """Build the badge from ``manifest.certificates`` (keyed by operation), failing closed.

        The verdict per certificate is the one ``from_certificate_paths`` applies to the JSON
        artefact; a required gate with no certificate in the manifest is recorded as failed.
        """
        req = tuple(required_gates) if required_gates is not None else DEFAULT_REQUIRED_GATES
        gates: dict[str, GateResult] = {}
        for operation, letter in _OPERATION_LETTERS.items():
            if operation not in certificates:
                continue
            try:
                gates[_CERTIFICATE_GATES[letter]] = _EVALUATE[letter](
                    letter, dict(certificates[operation])
                )
            except (KeyError, TypeError, ValueError) as exc:
                gates[_CERTIFICATE_GATES[letter]] = GateResult(
                    passed=False, details=f"{letter}: malformed certificate ({exc!r})"
                )
        for gate in req:
            if gate not in gates:
                gates[gate] = GateResult(
                    passed=False, details=f"no certificate in the manifest feeds gate {gate!r}"
                )
        return cls.from_gates(gates, required_gates=req)

    def to_dict(self) -> dict:
        """JSON-friendly serialisation."""
        return {
            "eligible": self.eligible,
            "missing_gates": list(self.missing_gates),
            "failed_gates": list(self.failed_gates),
            "required_gates": list(self.required_gates),
            "gates": {k: v.to_dict() for k, v in self.gates.items()},
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise the badge to a JSON string ready for disk."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def write(self, path: str | Path, *, indent: int = 2) -> Path:
        """Write the badge to ``path`` as JSON.

        Parent directories are created on demand. Returns the absolute
        path of the written file so downstream tooling (the regulatory
        package CLI, ULF-PR-27) can list emitted artifacts.
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(indent=indent))
        return out


__all__ = [
    "DEFAULT_REQUIRED_GATES",
    "PRODUCIBLE_GATES",
    "GateResult",
    "ValidationBadge",
    "require_producible_gates",
]
