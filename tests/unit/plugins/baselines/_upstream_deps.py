"""Optional third-party packages the vendored upstreams import, one flag per package (rule 18)."""

from __future__ import annotations

import pytest

#: The Shen 2024 upstream imports ``fastmri`` at module level (``diffusion/kspace_diffusion.py``).
try:
    import fastmri  # noqa: F401

    HAVE_FASTMRI = True
except ImportError:
    HAVE_FASTMRI = False

needs_fastmri = pytest.mark.skipif(
    not HAVE_FASTMRI,
    reason=(
        "fastmri is not installed: the Shen 2024 upstream imports it at module level. It is a "
        "declared dependency of plugins/spectramr_baselines; install that plugin with "
        "`pip install -e plugins/spectramr_baselines` to run these tests."
    ),
)
