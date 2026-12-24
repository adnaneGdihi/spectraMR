"""A ``pip install`` in a workflow must not carry an UPPER version bound.

Issue #839. The ``security`` job pinned ``setuptools>=78.1.1,<82``, the ceiling
copied from torch's own ``setuptools<82``. torch 2.13.0 dropped that ceiling, so
the copy became the only thing holding setuptools at 81.0.0 -- and when
PYSEC-2026-3447 landed (fixed in 83.0.0) the blocking job failed on every PR with
no version able to satisfy it.

The bound was correct when written. It went stale silently, and stayed invisible
because nothing had run since ~2026-07-13 (#831). **A bound copied from a
dependency's metadata is a snapshot, not a link.**

Lower bounds are fine and are how a CVE floor is expressed. An upper bound in CI
is the failure mode: it cannot track upstream, and it converts a fixable advisory
into an unsatisfiable gate -- the same "gate that can never go green" this repo
already rewrote ``lint-diff`` to avoid.

Let the real dependency resolver own ceilings. If a package genuinely constrains
another, pip enforces it loudly at install time; restating it here only adds a
second copy that can rot.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ROOTS = (
    _REPO_ROOT / ".github" / "workflows",
    _REPO_ROOT / ".github" / "actions",
)

# `pip install ...` up to end of line. Covers `python -m pip`, `--upgrade`, and
# quoted specs.
_PIP_INSTALL = re.compile(r"(?:python -m )?pip install [^\n]*")

# An upper bound: `<`, `<=`, or an exact `==` on a package spec. The operator must
# follow a package-name character OR A COMMA, and precede a digit, so a shell
# redirect (`< file`, `2>&1`) cannot false-positive.
#
# The comma is load-bearing and was missing in the first draft: the spec that
# caused #839 is `setuptools>=78.1.1,<82`, where the ceiling follows the `,` of a
# compound spec, not a name character. Without it this guard sailed past the exact
# string it was written to catch -- caught only because
# `test_upper_bound_regex_actually_matches_one` asserts against that literal.
_UPPER_BOUND = re.compile(r"[A-Za-z0-9_.,\-]\s*(?:<=?|==)\s*\d")


def _install_lines() -> list[tuple[Path, int, str]]:
    """Every `pip install` invocation across the workflow tree."""
    out: list[tuple[Path, int, str]] = []
    for root in _ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.yml")) + sorted(root.rglob("*.yaml")):
            for i, line in enumerate(path.read_text().splitlines(), 1):
                for m in _PIP_INSTALL.finditer(line):
                    out.append((path, i, m.group(0)))
    return out


def test_parser_finds_pip_installs() -> None:
    """Positive control.

    Without this, a regex that matches nothing makes every assertion below pass
    vacuously -- and a green suite would then be evidence of a broken parser
    rather than a clean tree.
    """
    found = _install_lines()
    assert len(found) >= 3, f"expected several pip installs, parsed {len(found)}"


def test_upper_bound_regex_actually_matches_one() -> None:
    """Second positive control: the *bound* detector, not just the line finder.

    Asserted against the exact string that caused #839. A detector that silently
    stopped matching would make `test_no_upper_bound_pins` pass forever.
    """
    assert _UPPER_BOUND.search("pip install --upgrade 'setuptools>=78.1.1,<82'")
    assert _UPPER_BOUND.search("pip install 'foo==1.2.3'")
    assert not _UPPER_BOUND.search("pip install --upgrade 'setuptools>=83.0.0'")
    assert not _UPPER_BOUND.search("pip install pip-audit")


# A cap is allowed only when another file in this repo owns it and still states it,
# so the workflow copy cannot outlive its reason. Key: the exact spec; value: owner.
_OWNED_CAPS: dict[str, str] = {
    # The baselines plugin declares this exact version; CI installs it --no-deps.
    "fastmri==0.3.0": "plugins/spectramr_baselines/pyproject.toml",
    # `make test-mutation` passes CLI flags that mutmut 3 removed.
    "mutmut<3": "Makefile",
}

_CAPPED_SPEC = re.compile(r"[A-Za-z0-9_.\-]+(?:\[[^\]]*\])?(?:[<>=!~]=?[0-9A-Za-z.*]+,?)+")


def _unowned_caps(cmd: str, owned: dict[str, str], root: Path) -> list[str]:
    """Capped specs in ``cmd`` that no owner file states verbatim."""
    bad: list[str] = []
    for spec in _CAPPED_SPEC.findall(cmd):
        if not _UPPER_BOUND.search(spec):
            continue
        owner = owned.get(spec)
        if owner is None or spec not in (root / owner).read_text():
            bad.append(spec)
    return bad


def test_owned_cap_exemption_is_narrow(tmp_path: Path) -> None:
    """Planted violations: an unlisted cap, a compound ceiling, and a stale owner."""
    (tmp_path / "owner.txt").write_text("needs foo==1.2.3 here")
    owned = {"foo==1.2.3": "owner.txt", "bar<3": "owner.txt"}
    assert _unowned_caps("pip install foo==1.2.3 --no-deps", owned, tmp_path) == []
    assert _unowned_caps("pip install 'baz==2.0'", owned, tmp_path) == ["baz==2.0"]
    assert _unowned_caps("pip install 'setuptools>=78.1.1,<82'", owned, tmp_path) == [
        "setuptools>=78.1.1,<82"
    ]
    # Listed, but the owner file no longer states it.
    assert _unowned_caps("pip install 'bar<3'", owned, tmp_path) == ["bar<3"]
    assert _unowned_caps("pip install 'setuptools>=83.0.0' pip-audit", owned, tmp_path) == []


def test_every_owned_cap_is_still_used() -> None:
    """The exemption table only shrinks: an entry no workflow uses must be removed."""
    used = " ".join(cmd for _, _, cmd in _install_lines())
    assert [spec for spec in _OWNED_CAPS if spec not in used] == []


@pytest.mark.parametrize(
    ("path", "lineno", "cmd"),
    _install_lines(),
    ids=[f"{p.name}:{n}" for p, n, _ in _install_lines()],
)
def test_no_upper_bound_pins(path: Path, lineno: int, cmd: str) -> None:
    """No `pip install` in CI may cap a version unless a repo file owns the cap. Issue #839."""
    bad = _unowned_caps(cmd, _OWNED_CAPS, _REPO_ROOT)
    assert not bad, (
        f"{path.relative_to(_REPO_ROOT)}:{lineno} caps a dependency: {bad} in {cmd!r}\n"
        "An upper bound in CI cannot track upstream. When the real constraint "
        "moves, this copy silently keeps the old ceiling, and a CVE fixed above "
        "it makes the job unsatisfiable (#839: setuptools<82 vs PYSEC-2026-3447 "
        "fixed in 83.0.0). Express CVE floors with `>=`; let pip own ceilings, or "
        "name the repo file that owns the cap in _OWNED_CAPS."
    )
