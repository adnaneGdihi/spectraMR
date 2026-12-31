"""The ``.bval`` and ``.bvec`` files of a diffusion series, without the imports of the scan sidecars."""

from __future__ import annotations

from pathlib import Path

__all__ = ["parse_bval_file", "parse_bvec_file"]


def parse_bval_file(path: Path) -> list[float]:
    """Read a BIDS .bval file → list of b-values (s/mm²).

    The file is whitespace-separated; some vendors put all values on one
    line, others split across lines.
    """
    text = path.read_text()
    # Replace newlines with spaces, then split on any whitespace.
    tokens = text.replace("\n", " ").split()
    return [float(t) for t in tokens if t.strip()]


def parse_bvec_file(path: Path) -> list[list[float]]:
    """Read a BIDS .bvec file → list of [bx, by, bz] gradient vectors.

    BIDS spec: 3 rows x N columns, whitespace-separated. We transpose to
    a list of length N where each entry is [x, y, z].
    """
    text = path.read_text()
    rows = [
        [float(t) for t in line.split() if t.strip()] for line in text.split("\n") if line.strip()
    ]
    if len(rows) != 3:
        raise ValueError(
            f"Expected 3 rows in .bvec file {path}; got {len(rows)}. "
            "BIDS spec: rows = (x, y, z), columns = N gradient directions."
        )
    n_directions = len(rows[0])
    if any(len(r) != n_directions for r in rows):
        raise ValueError(
            f".bvec file {path} has inconsistent column counts across rows: "
            f"{[len(r) for r in rows]}."
        )
    return [[rows[0][i], rows[1][i], rows[2][i]] for i in range(n_directions)]
