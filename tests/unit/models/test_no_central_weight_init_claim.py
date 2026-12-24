"""No model file claims an initialiser that does not exist.

The central ``weight_initialization`` module never had a caller and was deleted;
a comment deferring to it tells a reader the layers are initialised somewhere
they are not.
"""

from __future__ import annotations

import re
from pathlib import Path

import spectramr.models as models_pkg

_CLAIM = re.compile(r"centrali[sz]ed weight|weight_initialization module", re.IGNORECASE)


def _claims(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if _CLAIM.search(line)]


def test_the_detector_sees_the_claim() -> None:
    planted = "# Weight initialization handled by centralized weight_initialization module\n"
    assert _claims(planted)
    assert not _claims("# No-op: the layers keep PyTorch's default initialisation.\n")


def test_no_model_file_defers_to_a_central_initialiser() -> None:
    root = Path(models_pkg.__file__).parent
    offenders = {
        str(path.relative_to(root)): hits
        for path in sorted(root.rglob("*.py"))
        if (hits := _claims(path.read_text(encoding="utf-8")))
    }
    assert not offenders, offenders
