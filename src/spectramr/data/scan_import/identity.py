"""What an output is called when the name of its source may name a person.

Folders are often named for people. A numbered output says nothing of its source: which number stands
for which source is written to a key file beside the output, never in it, readable by its owner alone.
``spectramr infer`` numbers the outputs of DICOM inputs unless ``output.dicom_identity: source`` is
declared; ``spectramr import-scans`` numbers its subjects under ``--subjects numbered``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = ["KeyFile", "key_of", "numbered_subjects", "numbered_volumes"]


class KeyFile:
    """The key of the outputs in ``output``, beside it: the output can be passed on without it."""

    def __init__(self, output: Path, of: str) -> None:
        output = output.resolve()
        self.path = output.with_name(f"{output.name}_{of}_key.json")

    def require_new(self, key: dict[str, Any] | None = None) -> None:
        """Refuse to replace the key of earlier outputs, unless it is ``key`` itself."""
        if self.path.exists() and (key is None or self.path.read_text("utf-8") != _text(key)):
            raise ValueError(
                f"{self.path} exists and names the sources of earlier outputs; use a new folder"
            )

    def write(self, key: dict[str, Any]) -> Path:
        self.require_new(key)
        # Created with its mode, so that no moment leaves it open to others.
        with open(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            f.write(_text(key))
        return self.path


def _text(key: dict[str, Any]) -> str:
    return json.dumps(key, indent=2) + "\n"


def numbered_subjects(
    scans: Sequence[Path],
) -> tuple[dict[Path, str], dict[Path, str], dict[str, Any]]:
    """The subject (one per parent folder) and the file-name stem of each scan, and the key to both."""
    owners, stems, key = {}, {}, {}
    numbers = {name: i for i, name in enumerate(dict.fromkeys(s.parent.name for s in scans), 1)}
    for scan in scans:
        owners[scan] = f"sub-{numbers[scan.parent.name]:04d}"
        entry = key.setdefault(owners[scan], {"folder": scan.parent.name, "scans": {}})
        stems[scan] = f"{owners[scan]}_{len(entry['scans']) + 1:02d}"
        entry["scans"][stems[scan]] = str(scan)
    return owners, stems, key


def numbered_volumes[V: tuple[Path, str | None]](
    volumes: Sequence[V],
) -> dict[V, str]:
    """The name of each ``(path, volume)`` in input order; :func:`key_of` says what they stand for."""
    return {volume: f"scan-{i:04d}" for i, volume in enumerate(volumes, 1)}


def key_of(names: Mapping[tuple[Path, str | None], str]) -> dict[str, Any]:
    """What each name of :func:`numbered_volumes` stands for."""
    return {name: {"source": str(path), "volume": v} for (path, v), name in names.items()}
