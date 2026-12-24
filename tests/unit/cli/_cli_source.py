"""Source text of the CLI package, so whole-file negative asserts survive the split of ``cli/app.py``."""

from __future__ import annotations

from pathlib import Path

CLI_DIR = Path(__file__).resolve().parents[3] / "src" / "spectramr" / "cli"


def cli_source(*relpaths: str) -> str:
    """Concatenate ``relpaths`` (under ``cli/``), or ``app.py`` plus every ``commands/*.py`` that exists."""
    if relpaths:
        paths = [CLI_DIR / rel for rel in relpaths]
    else:
        paths = [CLI_DIR / "app.py", *sorted((CLI_DIR / "commands").glob("*.py"))]
    return "\n".join(p.read_text() for p in paths)
