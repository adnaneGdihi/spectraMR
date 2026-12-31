"""Ratchet on implemented-but-unwired code (non-negotiable 16).

A new entry means: call it from a production path, register it, or delete it. Existing
entries are baselined debt, not approval. After wiring or deleting, prune with
``SPECTRAMR_UPDATE_ARCH_BASELINE=1``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ._fitness_lib import ratchet
from ._unwired_scan import repo_unreferenced_symbols, unreferenced_symbols

pytestmark = pytest.mark.architecture


def test_no_new_unwired_symbols() -> None:
    meaning = "no production code names this symbol"
    new = sorted(ratchet("unwired_symbols.txt", set(repo_unreferenced_symbols()), meaning))
    assert not new, f"{len(new)} new entr(ies), {meaning}:\n" + "\n".join(new)


def _tree(root: Path, files: dict[str, str]) -> Path:
    for name, source in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return root


MOD = "src/spectramr/core/mod.py"


@pytest.mark.parametrize(
    "files",
    [
        pytest.param({MOD: "def orphan():\n    pass\n"}, id="function"),
        pytest.param({MOD: "class orphan:\n    pass\n"}, id="class"),
        pytest.param({MOD: "def orphan():\n    return orphan()\n"}, id="self-recursive"),
        pytest.param(
            {
                MOD: "def orphan():\n    pass\n",
                "src/spectramr/core/__init__.py": "from .mod import orphan\n__all__ = ['orphan']\n",
            },
            id="reexport-only",
        ),
        pytest.param(
            {MOD: 'def orphan():\n    pass\n\ndef _f():\n    """orphan"""\n_f()\n'},
            id="docstring-mention-only",
        ),
        pytest.param(
            {
                MOD: "def orphan():\n    pass\n",
                "tests/test_mod.py": "from spectramr.core.mod import orphan\norphan()\n",
            },
            id="test-caller-only",
        ),
    ],
)
def test_planted_unwired_symbol_is_reported(tmp_path: Path, files: dict[str, str]) -> None:
    assert f"{MOD}::orphan" in unreferenced_symbols(_tree(tmp_path, files))


@pytest.mark.parametrize(
    "files",
    [
        pytest.param({MOD: "@register_loss('x')\ndef orphan():\n    pass\n"}, id="registered"),
        pytest.param(
            {MOD: "class orphan:\n    pass\n", "src/spectramr/f.py": "T = 'core.mod.orphan'\n"},
            id="dotted-string",
        ),
        pytest.param(
            {MOD: "def orphan():\n    pass\n", "scripts/run.py": "from m import orphan\n"},
            id="script-caller",
        ),
    ],
)
def test_reached_symbol_is_not_reported(tmp_path: Path, files: dict[str, str]) -> None:
    assert f"{MOD}::orphan" not in unreferenced_symbols(_tree(tmp_path, files))
