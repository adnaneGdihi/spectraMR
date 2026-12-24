"""The planted cases of the health_check_manifest differential: the live checker's source,
ledger and allowlist, each with at most a few planted violations."""

from __future__ import annotations

import inspect
import random
import re
import textwrap
from dataclasses import dataclass

from bend_toolchain import BEND_ROOT

from scripts.ci import check_health_check_names as names_gate
from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker
from spectramr.infrastructure.validation.witness.checks import meta_orphan_checks as orphans

SET = BEND_ROOT / "dispatch" / "health_check_manifest"
MODEL = SET / "model.bend"
MANIFEST = [
    ln.strip()
    for ln in (SET / "manifest.txt").read_text().splitlines()
    if ln.strip() and not ln.startswith("#")
]
RUN = inspect.getsource(ConfigHealthChecker.run_all_checks)
#: The shim and every module of the config_health package as one text: the gate reads the
#: composed checker across files, and each plant needle occurs in exactly one of them.
MODULE = "\n\n".join(names_gate.read_sources().values())
COMMITTED_LEDGER = names_gate.LEDGER.read_text(encoding="utf-8")
#: The ledger as --refresh would write it: every case but "committed ledger" starts here, so
#: a planted violation is the only one in its case.
LEDGER = names_gate.LEDGER_HEADER + names_gate._render(names_gate.collect(MODULE)[0])
DEFINED = orphans.defined_check_methods()
INERT = set(orphans.KNOWN_INERT)
FATAL = names_gate.fatal_names(MODULE)
CALL_LINE = re.compile(
    r"^ +report\.results\.(append|extend)\(self\.(check_\w+)\(config\)\)\n", re.M
)
FIELDS = ("twice", "orphaned", "unknown", "stale", "reordered", "names", "fatal_silent")


@dataclass(frozen=True)
class Case:
    label: str
    run: str = RUN
    module: str = MODULE
    ledger: str = LEDGER
    inert: frozenset[str] = frozenset(INERT)
    #: twice, unknown, reordered: the planted truth where no Python decider exists.
    truth: tuple[bool, bool, bool] = (False, False, False)


def _lines() -> list[re.Match[str]]:
    return list(CALL_LINE.finditer(RUN))


def _cases() -> list[Case]:
    rng = random.Random(4196)
    lines = _lines()
    out = [Case("clean"), Case("committed ledger", ledger=COMMITTED_LEDGER)]
    for m in rng.sample(lines, 3):
        out.append(
            Case(
                f"repeat {m[2]}",
                run=RUN[: m.end()] + m[0] + RUN[m.end() :],
                truth=(True, False, True),
            )
        )
    for m in rng.sample(lines, 3):
        out.append(
            Case(f"drop {m[2]}", run=RUN[: m.start()] + RUN[m.end() :], truth=(False, False, True))
        )
    for _ in range(3):
        a, b = sorted(rng.sample(range(len(lines)), 2), key=lambda i: lines[i].start())
        la, lb = lines[a], lines[b]
        swapped = RUN[: la.start()] + lb[0] + RUN[la.end() : lb.start()] + la[0] + RUN[lb.end() :]
        out.append(Case(f"swap {la[2]} {lb[2]}", run=swapped, truth=(False, False, True)))
    m = rng.choice(lines)
    unknown = m[0].replace(m[2], "check_no_such_method")
    out.append(
        Case(
            "call unknown", run=RUN[: m.end()] + unknown + RUN[m.end() :], truth=(False, True, True)
        )
    )
    # Allowlist a check that runs, so the plant does not depend on KNOWN_INERT being non-empty.
    out.append(Case("run allowlisted", inert=frozenset({*INERT, m[2]})))
    # A dropped call that the allowlist names is inert, not orphaned.
    out.append(
        Case(
            f"inert {m[2]}",
            run=RUN[: m.start()] + RUN[m.end() :],
            inert=frozenset({*INERT, m[2]}),
            truth=(False, False, True),
        )
    )
    out.append(Case("allowlist outlives method", inert=frozenset({*INERT, "check_retired"})))
    emitted = sorted({n for v in names_gate.collect(MODULE)[0].values() for n in v} - set(FATAL))
    keyword = [n for n in emitted if MODULE.count(f'check_name="{n}"') >= 1]
    for name in rng.sample(keyword, 3):
        renamed = MODULE.replace(f'check_name="{name}"', f'check_name="{name}_renamed"')
        out.append(Case(f"rename {name}", module=renamed))
    once = [n for n in emitted if len(re.findall(rf"(?m)^check_\w+ .*\b{n}\b", LEDGER)) == 1]
    # A name in one ledger row only: dropping it is a set change, not a move between methods.
    for name in rng.sample(once, 3):
        ledger = re.sub(rf"(?m)(^check_\w+(?: \w+)*?) {re.escape(name)}\b", r"\1", LEDGER, count=1)
        assert ledger != LEDGER, name
        out.append(Case(f"unledger {name}", ledger=ledger))
    out.append(Case("ledger extra", ledger=LEDGER + "check_metric_backend_available ghost_name\n"))
    fatal_set = '        "domain_alignment",\n'
    assert MODULE.count(fatal_set) == 1
    out.append(
        Case(
            "fatal unemitted",
            module=MODULE.replace(fatal_set, fatal_set + '        "no_such_fatal_name",\n'),
        )
    )
    for name in FATAL:
        if MODULE.count(f'check_name="{name}"'):
            renamed = MODULE.replace(f'check_name="{name}"', f'check_name="{name}_renamed"')
            out.append(Case(f"rename fatal {name}", module=renamed))
    a, b = rng.sample(lines, 2)
    both = RUN[: a.end()] + a[0] + RUN[a.end() :]
    out.append(
        Case(
            f"repeat {a[2]} and rename",
            run=both,
            module=MODULE.replace(f'check_name="{keyword[0]}"', 'check_name="renamed_too"'),
            truth=(True, False, True),
        )
    )
    return out


CASES = _cases()


def _plant(module, old: str, new: str, name: str):
    """``name`` recompiled with ``old`` replaced once, in a copy of its module's namespace.

    Only the function is re-executed: rerunning either module would re-register the
    witness or need the script's ``__file__``.
    """
    src = textwrap.dedent(inspect.getsource(getattr(module, name)))
    assert src.count(old) == 1, f"the mutant no longer applies once: {old!r}"
    space = dict(vars(module))
    exec(compile(src.replace(old, new), module.__file__, "exec"), space)
    return space[name]
