"""Fitness function: every SSOT component is constructed only by its owner.

A component declared a single source of truth -- the settings loaded from YAML, the
data director, the DI container and the services it builds, the EMA copy of the
model, the model factory, and the run-scoped builders, loss and metric computers,
k-space processes and stores -- holds state that a second construction would split
or a build that a second construction would waste. The
owner table (``_constructor_owner_table.py``) names, per component, the one owning
call site and the deliberate extra sites with their reasons; the scanner
(``_constructor_owners.py``) resolves every call under ``src/spectramr`` through the
file's imports, so aliases, re-exports, function-local imports, ``getattr`` and
subclasses are attributed to the component they construct.

Every other call is debt, recorded per file in ``baselines/constructor_owners.json``.
The gate is hard on every edge:

* a call outside the owner table that its file's baseline count does not cover fails;
* a baselined count above the current one fails until it is lowered (shrink only);
* an owner-table site that matches no call fails as stale;
* a rule target its named module does not define (a re-export) fails, since it matches nothing;
* a malformed baseline, an unknown rule key, or an unparseable file fails.

The baseline is edited by hand and only downwards. Planted violations:
``tests/unit/architecture/test_constructor_owners_plants.py``.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

from ._constructor_owner_table import RULES
from ._constructor_owners import Rule, Scanner
from ._fitness_lib import BASELINE_DIR, REPO_ROOT, parse_file, src_files

pytestmark = pytest.mark.architecture

BASELINE = BASELINE_DIR / "constructor_owners.json"
Debt = dict[str, dict[str, int]]


def scan_tree(root: Path, rules: tuple[Rule, ...] = RULES) -> Scanner:
    """Parse every ``src/spectramr/**/*.py`` under ``root`` once."""
    files: dict[str, str | Path] = {
        p.relative_to(root).as_posix(): p for p in src_files(root / "src" / "spectramr")
    }
    return Scanner(files, rules)


def parse_baseline(text: str, rules: tuple[Rule, ...] = RULES) -> Debt:
    """The debt table, or ``ValueError`` -- a baseline that cannot be read gates nothing."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"baseline is not JSON: {exc}") from exc
    if not isinstance(data, dict) or set(data) - {"_doc"} != {"debt"}:
        raise ValueError(
            "baseline must be an object with exactly a 'debt' key (and an optional '_doc')"
        )
    debt, keys = data["debt"], {r.key for r in rules}
    if not isinstance(debt, dict):
        raise ValueError("'debt' must map rule key -> {path: count}")
    for key, per_file in debt.items():
        if key not in keys:
            raise ValueError(f"unknown rule key {key!r}; known: {sorted(keys)}")
        if not isinstance(per_file, dict) or not per_file:
            raise ValueError(f"debt[{key!r}] must be a non-empty {{path: count}} object")
        for path, count in per_file.items():
            if not (
                isinstance(path, str) and path.startswith("src/spectramr/") and path.endswith(".py")
            ):
                raise ValueError(f"debt[{key!r}]: {path!r} is not a src/spectramr/*.py path")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError(f"debt[{key!r}][{path!r}] = {count!r}: counts are integers >= 1")
    return debt


def violations(scanner: Scanner, debt: Debt, rules: tuple[Rule, ...] = RULES) -> list[str]:
    """Calls outside the owner table beyond the baseline, counts above the current
    ones (shrink only), and unparseable files. Empty means green."""
    out = list(scanner.unparseable)
    sites = scanner.sites()
    for rule in rules:
        allowed = {(path, qual) for path, qual, _ in rule.owners}
        residual: Counter[str] = Counter()
        where: dict[str, list[str]] = {}
        for (path, qual), n in sites[rule.key].items():
            if (path, qual) not in allowed:
                residual[path] += n
                where.setdefault(path, []).append(qual)
        recorded = debt.get(rule.key, {})
        for path in sorted(set(residual) | set(recorded)):
            now, cap = residual[path], recorded.get(path, 0)
            if now > cap:
                if rule.route:
                    route = f"Route through {rule.route}"
                elif rule.owners:
                    route = f"Route through {'::'.join(rule.owners[0][:2])}"
                else:
                    route = "No site is sanctioned for this component"
                out.append(
                    f"[{rule.key}] {path}: {now} call(s) outside the owner table, in "
                    f"{sorted(where[path])}; the baseline allows {cap}. {route}."
                )
            elif now < cap:
                fix = "remove the entry" if now == 0 else f"lower the entry to {now}"
                out.append(
                    f"[{rule.key}] {path}: baseline records {cap} but {now} remain -- {fix}."
                )
    return out


def stale_sites(scanner: Scanner, rules: tuple[Rule, ...] = RULES) -> list[str]:
    """Owner-table sites that match no call: renamed, moved or deleted."""
    sites = scanner.sites()
    return [
        f"[{rule.key}] owner-table site {path}::{qual} matches no call -- fix the "
        "entry; a stale one would sanction the next call that reuses its name."
        for rule in rules
        for path, qual, _ in rule.owners
        if not sites[rule.key].get((path, qual))
    ]


def undefined_targets(root: Path, rules: tuple[Rule, ...] = RULES) -> list[str]:
    """Rule targets in ``spectramr`` whose module does not define the name at top level.

    The scanner follows a call through re-exports to the defining module, so a target
    that names a re-exporting package matches no call and the rule gates nothing.
    """
    import ast

    out = []
    for rule in rules:
        module, name = rule.target
        if not module.startswith("spectramr."):
            continue
        rel = Path("src", *module.split("."))
        path = next((p for p in (root / rel.with_suffix(".py"), root / rel / "__init__.py")
                     if p.is_file()), None)
        if path is None:
            out.append(f"[{rule.key}] target module {module} does not exist")
            continue
        body = parse_file(path).body
        defined = {n.name for n in body if isinstance(n, ast.FunctionDef | ast.ClassDef)}
        if name not in defined:
            out.append(
                f"[{rule.key}] target {module}.{name} is not defined there (a re-export?); "
                "name the defining module or the rule matches no call."
            )
    return out


@cache
def _live() -> Scanner:
    return scan_tree(REPO_ROOT)


def test_constructor_owners_hold() -> None:
    debt = parse_baseline(BASELINE.read_text(encoding="utf-8"))
    problems = violations(_live(), debt) + stale_sites(_live()) + undefined_targets(REPO_ROOT)
    assert not problems, "Constructor-owner gate:\n  " + "\n  ".join(problems)


def test_every_owner_table_site_states_a_reason() -> None:
    blank = [(r.key, p, q) for r in RULES for p, q, why in r.owners if not why.strip()]
    assert not blank, f"owner-table sites without a reason: {blank}"
