"""The index of the inputs of ``spectramr infer``: the one the loader reads, and the one kept."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from spectramr.data.index.inference_manifest import InferenceIndex, write_inference_manifest
from spectramr.data.scan_import.identity import KeyFile, key_of
from spectramr.pipelines.scan_inputs import ScanInputs
from spectramr.shared.utils.safe_io import publish_text

__all__ = ["written_index"]


@contextmanager
def written_index(config: Any, scans: ScanInputs, kept: Path) -> Generator[InferenceIndex]:
    """The manifest of ``scans``, to be read inside the block: the file ``kept`` itself.

    Where the inputs are numbered (:mod:`spectramr.data.scan_import.identity`) the manifest, which
    holds their paths, is a private temporary file instead; ``kept`` then lists the numbers and the
    key file beside the output folder says what they stand for.
    """
    args = (scans.volumes, scans.dataset_type)
    if not scans.names:
        yield write_inference_manifest(config, scans.paths, kept, *args)
        return
    KeyFile(kept.parent, "input").write(key_of(scans.names))
    publish_text(kept, json.dumps({"inputs": scans.stamp()}, indent=2) + "\n")
    with tempfile.TemporaryDirectory(prefix="spectramr_infer_") as private:
        yield write_inference_manifest(config, scans.paths, Path(private) / kept.name, *args)
