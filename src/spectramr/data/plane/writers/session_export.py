"""One HDF5 file per scored session item: every named output of a network with its units."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.plane._native import native

__all__ = ["SESSION_OUTPUTS_SUBDIR", "SessionOutputWriter"]

SESSION_OUTPUTS_SUBDIR = "session_outputs"


class SessionOutputWriter:
    """Writes ``<name>.h5``: each field a dataset with ``units`` and ``description`` attributes,
    ``attrs`` and the run's ``provenance`` on the file. A name written twice raises, and so does a
    file of an earlier run unless ``replace``."""

    def __init__(
        self, out_dir: str | Path, provenance: Mapping[str, Any], *, replace: bool = True
    ) -> None:
        self.replace = replace
        self.out_dir = Path(out_dir)
        self.provenance = dict(provenance)
        self.paths: list[Path] = []

    def add(
        self,
        name: str,
        fields: Mapping[str, tuple[np.ndarray, str, str]],
        attrs: Mapping[str, Any],
    ) -> None:
        path = self.out_dir / f"{name}.h5"
        if path in self.paths:
            raise ValueError(f"{path.name} was already written by this pass")
        if path.exists() and not self.replace:
            raise FileExistsError(f"{path} is of an earlier run; give another --output")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        native.write_h5(
            path,
            {key: np.ascontiguousarray(value) for key, (value, _, _) in fields.items()},
            compression="gzip",
            compression_opts=1,
            attrs={**self.provenance, **attrs},
            dataset_attrs={
                key: {"units": units, "description": text}
                for key, (_, units, text) in fields.items()
            },
        )
        self.paths.append(path)
