"""SPEC-LIFECYCLE-001 X3: the lane-C operations are registered from a cold import of the package."""

import subprocess
import sys

NAMES = ["ema_select", "fisher_diagonal", "mode_connectivity", "soup_greedy", "soup_uniform", "swa"]


# Characterization changed on purpose: the lane-C prototypes were unregistered; they now register.
def test_the_six_consolidation_operations_are_registered_from_a_cold_import():
    code = (
        "import spectramr.infrastructure.checkpoint_ops as c;"
        "from spectramr.infrastructure.checkpoint_ops.registry import CHECKPOINT_OPS as R;"
        f"print(sorted(n for n in R if n in {NAMES!r}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == str(NAMES)
