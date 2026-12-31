"""The oracle imports whatever the session imported before it."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch_geometric")


@pytest.mark.skipif(importlib.util.find_spec("torchkbnufft") is None, reason="no torchkbnufft")
def test_the_oracle_imports_after_torch_geometric() -> None:
    # A process of its own: both packages compile or patch once, at their first import.
    code = (
        "import torch, torch_geometric\n"
        "patched = torch.index_select\n"
        "from tests.utils.tkbn_oracle import have_tkbn\n"
        "assert have_tkbn() and torch.index_select is patched\n"
    )
    root = Path(__file__).resolve().parents[2]
    ran = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr[-2000:]
