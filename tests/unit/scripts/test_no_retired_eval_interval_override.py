"""Guard: nothing may emit the retired ``validation.eval_interval`` override.

The key was retired in favour of ``validation.schedule.interval_steps`` (RENAMES) and now raises
at config load, so a script that still passes ``--override validation.eval_interval=N`` turns
every smoke run red. ``docs/audits`` and ``TODO`` quote the old spelling as history and are
excluded.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCAN_ROOTS = ("scripts", "src", "docs", "experiments", ".github", ".claude", "Makefile")
SKIP_PREFIXES = ("docs/audits/",)
SUFFIXES = {".sh", ".sbatch", ".py", ".md", ".rst", ".yml", ".txt", ".mk", ""}
PATTERN = re.compile(r"validation\.eval_interval\s*=")


def find_violations(root: Path) -> list[str]:
    hits: list[str] = []
    for name in SCAN_ROOTS:
        base = root / name
        files = [base] if base.is_file() else sorted(base.rglob("*")) if base.is_dir() else []
        for path in files:
            rel = path.relative_to(root).as_posix()
            if not path.is_file() or rel.startswith(SKIP_PREFIXES):
                continue
            if path.suffix not in SUFFIXES or ".venv" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), 1):
                if PATTERN.search(line):
                    hits.append(f"{rel}:{lineno}")
    return hits


PLANTS = {
    "shell_double_quoted": (
        "scripts/ci/plant.sh",
        '  --override "validation.eval_interval=${TRAIN_ITERS}" \\\n',
    ),
    "shell_unquoted": ("scripts/ci/plant.sbatch", "run --override validation.eval_interval=5\n"),
    "python_fstring": (
        "src/spectramr/cli/plant.py",
        'overrides += ["--override", f"validation.eval_interval={n}"]\n',
    ),
    "markdown_example": (
        "experiments/inprogress/PLANT.md",
        '    --override "validation.eval_interval=5" \\\n',
    ),
    "rst_example": ("docs/plant.rst", "   ``validation.eval_interval = 5``\n"),
}


@pytest.mark.parametrize("shape", sorted(PLANTS))
def test_planted_violation_is_detected(tmp_path: Path, shape: str) -> None:
    rel, body = PLANTS[shape]
    target = tmp_path / rel
    target.parent.mkdir(parents=True)
    target.write_text(body)
    assert find_violations(tmp_path) == [f"{rel}:1"]


def test_canonical_spelling_and_audit_history_are_not_flagged(tmp_path: Path) -> None:
    ok = tmp_path / "scripts/ci/ok.sh"
    ok.parent.mkdir(parents=True)
    ok.write_text('--override "validation.schedule.interval_steps=${N}"\n')
    hist = tmp_path / "docs/audits/old.md"
    hist.parent.mkdir(parents=True)
    hist.write_text('f"validation.eval_interval={n}"\n')
    assert find_violations(tmp_path) == []


def test_repository_emits_no_retired_eval_interval_override() -> None:
    assert find_violations(REPO_ROOT) == []
