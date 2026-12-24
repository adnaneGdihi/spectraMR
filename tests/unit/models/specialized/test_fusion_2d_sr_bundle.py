"""Regression: importing the fusion 2.5D SR bundle must not touch builtins."""

import subprocess
import sys


def test_import_does_not_inject_patch_into_builtins() -> None:
    code = (
        "import builtins\n"
        "import spectramr.models.specialized.fusion_2d_sr_bundle\n"
        "assert not hasattr(builtins, 'patch'), 'builtins.patch was injected'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
