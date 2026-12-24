"""Digests of what the retired Python writers (``data/writers``) produced for the cases below.

``owner_frozen.json`` was captured from the Python backend before it was deleted; the plane
writers are held to it by decoded content, not by file bytes where the encoders differ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

_FILE = Path(__file__).parent / "owner_frozen.json"
FROZEN: dict[str, str] = json.loads(_FILE.read_text())["digests"] if _FILE.exists() else {}


def canon(obj: Any) -> Any:
    """A JSON-able form of ``obj`` in which arrays carry their dtype, shape and bytes."""
    if isinstance(obj, np.ndarray):
        data = np.ascontiguousarray(obj)
        return [
            "array",
            str(obj.dtype),
            list(obj.shape),
            hashlib.blake2b(data.tobytes()).hexdigest(),
        ]
    if isinstance(obj, dict):
        return {str(k): canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [canon(v) for v in obj]
    if isinstance(obj, (np.generic, np.dtype)):
        return repr(obj)
    return obj if isinstance(obj, (str, int, float, bool, type(None))) else repr(obj)


def digest(obj: Any) -> str:
    return hashlib.blake2b(
        json.dumps(canon(obj), sort_keys=True).encode(), digest_size=8
    ).hexdigest()


def frozen(key: str) -> str:
    """The recorded digest of ``key``; a case with no record is a defect of the test."""
    return FROZEN[key]
