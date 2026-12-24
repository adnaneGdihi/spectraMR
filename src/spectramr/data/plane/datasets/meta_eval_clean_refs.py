"""``MetaEvalCleanRefsDataset`` on the plane: the owner's constructor over a Rust index and item core
(``spectramr_io/.../datasets/clean_refs.rs``, family ``meta_eval_clean_refs``).

The shell lists the ``.pt`` files as the owner does (sorted, capped at ``max_subjects``). Rust
opens each one with the crate's ``weights_only`` unpickler, picks the owner's tensor (a dict's
``image``, ``clean`` or first other value, and its ``coil_axis``), coerces it as
``_as_channel_slice`` does and casts it to float32; the shell returns ``(stem, tensor)``, moved to
``device`` when given, or ``None`` when the picked value is no tensor. A caller's ``loader`` is
Python code and raises ``NotImplementedError`` by name. No production route builds this class
(the meta-evaluation CLI calls ``load_clean_volumes``), so it has no ``build_plane_spec``
derivation. Equivalence: bitwise.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.plane._native import native
from spectramr.data.plane.datasets.flow_synthetic import _Fields
from spectramr.data.plane.image import ScalarImage

FAMILY = "meta_eval_clean_refs"


class MetaEvalCleanRefsDataset(torch.utils.data.Dataset):
    """Map-style dataset over ``.pt`` clean-reference volumes."""

    def __init__(
        self,
        input_dir: str | Path,
        *,
        max_subjects: int = 50,
        device: torch.device | None = None,
        loader: Callable[[Path], object] | None = None,
    ) -> None:
        super().__init__()
        self.input_dir = Path(input_dir)
        if not self.input_dir.is_dir():
            raise FileNotFoundError(f"Clean-refs directory not found: {self.input_dir}")
        if loader is not None:
            native.DatasetIndex.refuse(FAMILY, [("loader", getattr(loader, "__name__", "loader"))])
        self.device = device
        self._files: list[Path] = sorted(self.input_dir.glob("*.pt"))[:max_subjects]
        entries = [(str(fp), None, fp.stem, [], []) for fp in self._files]
        self._core = native.DatasetIndex(FAMILY, entries, [])

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor] | None:
        """Return ``(stem, tensor)`` for ``idx`` — ``None`` if the file is malformed."""
        if idx < 0:
            idx += len(self)
        item = self._core.get(idx, ScalarImage, _Fields, read_nifti)
        if "image" not in item:
            return None
        t = item["image"]
        if self.device is not None:
            t = t.to(self.device)
        return self._files[idx].stem, t
