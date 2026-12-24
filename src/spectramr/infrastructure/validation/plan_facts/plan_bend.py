"""Render one arm's ``PLAN.bend`` from its facts, and check it with the Bend kernel.

Each intent is a registered part (``plan_parts``): a closed theorem over the one proven
decision model it imports, named for the intent it states, so a failing plan says
which intent the run breaks. An intent the code base cannot state for the arm is
unverified, never rendered as a pass.

The check runs every theorem in one file under one ``bend`` call. Bend stops at the
first refuted theorem, so only when that file does not check is each intent re-run
alone, importing only its own model, to name every intent the arm breaks.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from spectramr.infrastructure.validation.plan_facts import intents as _intents  # noqa: F401
from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    PLAN_PARTS,
    PlanPart,
    Theorem,
    Unverified,
    render_parts,
)

__all__ = [
    "BEND_ABSENT",
    "MODELS",
    "MODELS_ROOT",
    "PlanVerdict",
    "WrongBendError",
    "check_plan",
    "plan_status",
    "render_plan",
]

#: The proven models a plan may import, by alias, as paths under ``verification/bend``.
MODELS: dict[str, str] = {p.alias: p.model_rel for p in PLAN_PARTS.values()}

#: The wheel's copy of ``verification/bend`` (``force-include`` in pyproject.toml).
_PACKAGED = Path(__file__).resolve().parents[3] / "_verification_bend"
#: ``verification/bend``: the wheel's copy when installed, else the source checkout's.
MODELS_ROOT = (
    _PACKAGED
    if _PACKAGED.is_dir()
    else Path(__file__).resolve().parents[5] / "verification" / "bend"
)

_TIMEOUT_S = 600
#: The reason every theorem's intent carries when no ``bend`` binary is found.
BEND_ABSENT = "bend not installed"
_CHECKS = "ALL PROOFS CHECK"
_BEND_2 = re.compile(r"^bend 2\.\d", re.M)
#: A refutation: an equality the kernel evaluated the other way, located at a theorem.
_REFUTED = re.compile(r"^- expected *:.*\n- observed *:.*\n(?:.*\n)*?Location: *(\w+)", re.M)

Item = tuple[PlanPart, Theorem]


class WrongBendError(RuntimeError):
    """The ``bend`` that would run is not Bend 2 (the cargo ``bend-lang`` has the same name)."""


def plan_status(failed: bool, unverified: bool) -> str:
    """The arm's verdict (Article 5): ``failed`` over ``partial`` over ``proven``.

    ``unverified`` is any applicable intent that was not decided; it is never a pass.
    """
    if failed:
        return "failed"
    return "partial" if unverified else "proven"


@dataclass(frozen=True)
class PlanVerdict:
    """The plan's outcome per intent, and the arm's verdict over every applicable intent.

    ``status`` is ``failed`` when any intent is refuted, else ``partial`` when any is
    unverified, else ``proven``: an unverified intent is never a pass (Article 5).
    ``prover_error`` is set when the kernel could not decide some theorem (a missing
    model file, a timeout, output that is neither a proof nor a refutation).
    ``bend_absent`` is set when no ``bend`` binary was found: every theorem is then
    unverified with the reason ``BEND_ABSENT``, a reported state rather than an error.
    """

    failed: tuple[str, ...]
    unverified: tuple[str, ...]
    output: str
    passed: tuple[str, ...] = ()
    reasons: dict[str, str] = field(default_factory=dict)
    prover_error: str | None = None
    bend_absent: bool = False
    #: Unverified intents whose facts could not be read (``Unverified.unread``).
    unread: tuple[str, ...] = ()

    @property
    def status(self) -> str:
        return plan_status(bool(self.failed), bool(self.unverified or self.prover_error))

    @property
    def proven(self) -> bool:
        return self.status == "proven"


def _theorem(name: str, claim: str) -> str:
    return f"def {name}() -> {{{claim} == True{{}} : Bool}}:\n  {{==}}\n"


def _file(items: list[Item]) -> str:
    head = "import Base\n" + "".join(
        f"import ./models/{p.alias}.bend as {p.alias}\n" for p, _ in items
    )
    prelude = "\n".join(t.prelude for _, t in items)
    return head + "\n" + prelude + "\n" + "\n".join(_theorem(t.name, t.claim) for _, t in items)


def _split(facts: ArmFacts) -> tuple[list[Item], dict[str, str]]:
    """``(theorems to check, {unverified intent: why})``, both in registry order."""
    theorems, why, _ = _split_unread(facts)
    return theorems, why


def _split_unread(facts: ArmFacts) -> tuple[list[Item], dict[str, str], tuple[str, ...]]:
    """``_split`` plus the unverified intents whose facts could not be read."""
    theorems: list[Item] = []
    why: dict[str, str] = {}
    unread: list[str] = []
    for part, r in render_parts(facts):
        if isinstance(r, Unverified):
            why[r.name] = r.why
            if r.unread:
                unread.append(r.name)
            continue
        theorems.append((part, r))
        if r.partial is not None:
            why[r.name] = r.partial
    return theorems, why, tuple(unread)


def render_plan(facts: ArmFacts) -> tuple[str, tuple[str, ...]]:
    """``(PLAN.bend text, unverified intent names)`` for one arm."""
    theorems, why = _split(facts)
    return _file(theorems), tuple(why)


def _bend_binary() -> str | None:
    """The ``bend`` on PATH, else the installer's; ``None`` when absent, raises when not Bend 2."""
    found = shutil.which("bend")
    fallback = Path.home() / ".bend" / "bin" / "bend"
    if not found and not fallback.is_file():
        return None
    return _require_bend_2(found or str(fallback))


@cache
def _require_bend_2(binary: str) -> str:
    try:
        proc = subprocess.run(
            [binary, "version"],
            env=dict(os.environ, BEND_NO_TELEMETRY="1"),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        said = (proc.stdout + proc.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        proc, said = None, f"{type(exc).__name__}: {exc}"
    if proc is None or proc.returncode != 0 or not _BEND_2.search(said):
        first = said.splitlines()[0] if said else "nothing"
        raise WrongBendError(
            f"{binary} is not Bend 2: `{binary} version` answered {first!r}. "
            "Put the directory of the Bend 2 binary (~/.bend/bin) first on PATH."
        )
    return binary


def _classify(out: str, rc: int, names: set[str]) -> tuple[set[str], str | None]:
    """``(refuted intents, None)`` when the kernel decided, ``(set(), why)`` when it did not."""
    if rc == 0 and _CHECKS in out:
        return set(), None
    refuted = {m.group(1) for m in _REFUTED.finditer(out)}
    if rc != 0 and refuted and refuted <= names:
        return refuted, None
    tail = " | ".join(out.strip().splitlines()[-3:])
    return set(), f"bend exited {rc} with neither a proof nor a refutation: {tail[:300]}"


class _Prover:
    def __init__(self, bend: str, work: Path, verdict: bool) -> None:
        self.args = [bend, "PLAN.bend", *(["--verdict"] if verdict else [])]
        self.work = work
        self.env = dict(os.environ, BEND_NO_TELEMETRY="1")
        self.env["PATH"] = os.pathsep.join(
            [str(Path.home() / ".elan" / "bin"), self.env.get("PATH", "")]
        )
        self.outputs: list[str] = []

    def __call__(self, items: list[Item], label: str) -> tuple[set[str], str | None]:
        (self.work / "PLAN.bend").write_text(_file(items))
        try:
            proc = subprocess.run(
                self.args,
                cwd=self.work,
                env=self.env,
                capture_output=True,
                text=True,
                timeout=_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            self.outputs.append(f"[{label}]\ntimed out after {_TIMEOUT_S} s")
            return set(), f"bend timed out after {_TIMEOUT_S} s"
        out = proc.stdout + proc.stderr
        self.outputs.append(f"[{label}]\n{out}")
        return _classify(out, proc.returncode, {t.name for _, t in items})


def _prove(prove: _Prover, theorems: list[Item]) -> tuple[set[str], dict[str, str]]:
    """``(refuted, {undecided intent: why})``: one batch run, split per intent only on failure."""
    refuted, why = prove(theorems, "batch")
    if why is None and not refuted:
        return set(), {}
    if why is not None and why.startswith("bend timed out"):
        return set(), {t.name: why for _, t in theorems}
    refuted, undecided = set(), {}
    for item in theorems:
        one, one_why = prove([item], item[1].name)
        refuted |= one
        if one_why is not None:
            undecided[item[1].name] = one_why
    return refuted, undecided


def check_plan(
    facts: ArmFacts, models_root: Path = MODELS_ROOT, *, verdict: bool = True
) -> PlanVerdict:
    """Prove the arm's plan; ``failed`` names each intent the kernel refuted.

    Without ``bend`` no theorem is run: each one's intent is unverified with the reason
    ``BEND_ABSENT`` and ``bend_absent`` is set, so the plan reads ``partial``, never proven.
    A ``bend`` that is not Bend 2 raises ``WrongBendError``.
    """
    bend = _bend_binary()
    theorems, reasons, unread = _split_unread(facts)
    if bend is None:
        for _, t in theorems:
            reasons.setdefault(t.name, BEND_ABSENT)
        order = list(PLAN_PARTS)
        return PlanVerdict(
            failed=(),
            unverified=tuple(n for n in order if n in reasons),
            output="",
            reasons=reasons,
            bend_absent=True,
            unread=unread,
        )
    with tempfile.TemporaryDirectory(prefix="plan_bend_") as tmp:
        work = Path(tmp)
        (work / "models").mkdir()
        prove = _Prover(bend, work, verdict)
        try:
            for p, _ in theorems:
                shutil.copy(models_root / p.model_rel, work / "models" / f"{p.alias}.bend")
        except OSError as exc:
            refuted, undecided = (
                set(),
                {t.name: f"a proven model is missing: {exc}" for _, t in theorems},
            )
        else:
            refuted, undecided = _prove(prove, theorems) if theorems else (set(), {})
    for name, why in undecided.items():
        reasons.setdefault(name, why)
    order = list(PLAN_PARTS)
    failed = tuple(n for n in order if n in refuted)
    error = "; ".join(sorted(set(undecided.values()))) or None
    return PlanVerdict(
        failed=failed,
        unverified=tuple(n for n in order if n in reasons),
        output="\n".join(prove.outputs),
        passed=tuple(
            t.name for _, t in theorems if t.name not in refuted and t.name not in reasons
        ),
        reasons=reasons,
        prover_error=error,
        unread=unread,
    )
