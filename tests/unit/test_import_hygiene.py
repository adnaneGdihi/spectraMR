"""``src/`` stays free of unsorted (I001) and unused (F401) imports."""

import shutil
import subprocess
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
# Registration-order-sensitive: its import order is behaviour, so it is not auto-sorted.
EXCLUDED = "src/spectramr/models/generators/__init__.py"


def test_src_has_no_unsorted_or_unused_imports():
    ruff = shutil.which("ruff")
    assert ruff is not None, "ruff is a dev dependency; install with pip install -e '.[dev]'"
    result = subprocess.run(
        [
            ruff,
            "check",
            str(SRC),
            "--select",
            "I001,F401",
            "--no-fix",
            "--output-format=concise",
            "--extend-exclude",
            EXCLUDED,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout
