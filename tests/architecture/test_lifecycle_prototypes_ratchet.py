"""Part-I ratchet for SPEC-LIFECYCLE-001 prototypes (non-negotiable 15, 20).

Every ``pytest.mark.xfail`` whose reason starts with ``SPEC-LIFECYCLE-001`` must be strict, must
name the exception it expects (``raises=``), and must cite a REQ-ID that ``REQUIREMENTS.md`` lists.
A bare or non-strict xfail would pass on an ImportError or a fixture typo. The count may rise
during Part I; the falling-only phase arrives with its baseline marker file.
"""

from __future__ import annotations

import ast
import re

import pytest

from ._fitness_lib import REPO_ROOT

pytestmark = pytest.mark.architecture

PREFIX = "SPEC-LIFECYCLE-001"
REQUIREMENTS = REPO_ROOT / "docs" / "specs" / "lifecycle" / "REQUIREMENTS.md"
_REQ_LINE = re.compile(r"^- ([A-Z]+\d+[a-z]*)\b", re.MULTILINE)


def requirement_ids(text: str) -> frozenset[str]:
    return frozenset(_REQ_LINE.findall(text))


def _is_xfail(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "xfail"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "mark"
    )


def violations(source: str, known_ids: frozenset[str], where: str = "<src>") -> list[str]:
    """One message per defective SPEC-LIFECYCLE-001 xfail in ``source``."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not _is_xfail(node):
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        reason = kw.get("reason")
        if not (isinstance(reason, ast.Constant) and str(reason.value).startswith(PREFIX)):
            continue
        at = f"{where}:{node.lineno}"
        strict = kw.get("strict")
        if not (isinstance(strict, ast.Constant) and strict.value is True):
            found.append(f"{at} xfail is not strict=True")
        if "raises" not in kw:
            found.append(f"{at} xfail has no raises=")
        req = str(reason.value)[len(PREFIX) :].split()
        if not req or req[0] not in known_ids:
            found.append(f"{at} unknown REQ-ID {req[0] if req else '<none>'!r}")
    return found


def _scan_tests() -> tuple[list[str], int]:
    known = requirement_ids(REQUIREMENTS.read_text(encoding="utf-8"))
    found: list[str] = []
    count = 0
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        if path.name == "test_lifecycle_prototypes_ratchet.py":
            continue
        text = path.read_text(encoding="utf-8")
        if PREFIX not in text:
            continue
        count += text.count(PREFIX)
        found += violations(text, known, str(path.relative_to(REPO_ROOT)))
    return found, count


def test_requirements_file_is_present_and_parsed() -> None:
    assert {"X1", "X4"} <= requirement_ids(REQUIREMENTS.read_text(encoding="utf-8"))


def test_every_lifecycle_xfail_is_strict_typed_and_traceable() -> None:
    found, count = _scan_tests()
    assert found == []
    assert count > 0, "the scan matched nothing, so a pass would prove nothing"


_KNOWN = frozenset({"X1", "X4"})
_GOOD = '@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="SPEC-LIFECYCLE-001 X1")\ndef t(): ...'


class TestPlantedViolations:
    def test_a_conforming_xfail_is_clean(self) -> None:
        assert violations(_GOOD, _KNOWN) == []

    def test_non_strict_xfail_is_flagged(self) -> None:
        src = _GOOD.replace("strict=True", "strict=False")
        assert [m.split(" ", 1)[1] for m in violations(src, _KNOWN)] == ["xfail is not strict=True"]

    def test_missing_strict_is_flagged(self) -> None:
        src = _GOOD.replace("strict=True, ", "")
        assert any("not strict" in m for m in violations(src, _KNOWN))

    def test_missing_raises_is_flagged(self) -> None:
        src = _GOOD.replace("raises=NotImplementedError, ", "")
        assert [m.split(" ", 1)[1] for m in violations(src, _KNOWN)] == ["xfail has no raises="]

    def test_unknown_req_id_is_flagged(self) -> None:
        src = _GOOD.replace("X1", "Z99")
        assert any("unknown REQ-ID 'Z99'" in m for m in violations(src, _KNOWN))

    def test_reason_without_req_id_is_flagged(self) -> None:
        src = _GOOD.replace(" X1", "")
        assert any("unknown REQ-ID" in m for m in violations(src, _KNOWN))

    def test_module_level_pytestmark_is_scanned(self) -> None:
        src = "pytestmark = pytest.mark.xfail(reason='SPEC-LIFECYCLE-001 X1')"
        assert len(violations(src, _KNOWN)) == 2

    def test_other_xfails_are_ignored(self) -> None:
        assert violations("@pytest.mark.xfail(reason='flaky')\ndef t(): ...", _KNOWN) == []
