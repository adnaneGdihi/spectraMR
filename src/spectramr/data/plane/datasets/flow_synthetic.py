"""``FlowSyntheticDataset`` on the plane: the owner's constructor over a Rust generator
(``spectramr_io/.../datasets/flow.rs`` over ``kernels/synth/flow_phantom.rs`` and ``masks/kt.rs``).

Item ``subject * X + x`` is readout slice ``x`` of one analytic 4D-flow phantom, as the owner's
``FlowSample`` dict (keys, order, shapes and dtypes the owner's). Python derives the owner's seeds
once, at construction: ``plan.stream("flow_synthetic", split, subject)`` for the phantom and its
mask, ``(f"{split}.noise", subject * X + x)`` for the noise, recorded per entry, so the digest
names the data and every item is fixed per (root, split, subject, slice) as the owner's. The
draws are Philox (``rng.Stream``), not torch's generator: values equal the owner's in
distribution, and given the owner's draws every key agrees within float32 rounding and the mask
exactly (``datasets/tests_flow.rs``). Differences: an index outside ``[-len, len)`` raises
``IndexError``, and the mask's centre-box refusal is raised at construction, not per item.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.data.encodings import read_nifti
from spectramr.data.plane._native import native
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane_spec.family_options import flow_synthetic_options

FAMILY = "flow_synthetic"


class _Fields:
    """The item's container: the owner's plain dict, not a ``Subject``."""

    @staticmethod
    def _plane_rebuild(items: Any, attrs: Any, count: int) -> dict[str, Any]:
        return dict(items)


class FlowSyntheticDataset(torch.utils.data.Dataset):
    """Readout slices of ``n_subjects`` phantoms, subject-major."""

    def __init__(
        self, block: Any, venc: float, encoding_scheme: str, split: str, plan: SeedPlan
    ) -> None:
        self.block = block
        self.venc = float(venc)
        self.scheme = encoding_scheme
        self.split = split
        self.plan = plan
        self.n_subjects = block.train_subjects if split == "train" else block.val_subjects
        n_slices = int(block.grid[0])
        entries = []
        for subject in range(self.n_subjects):
            subject_seed = self._subject_seed(subject)
            for x in range(n_slices):
                noise_seed = plan.stream(
                    SeedStream.FLOW_SYNTHETIC, f"{split}.noise", subject * n_slices + x
                )
                meta = [
                    ("subject", subject),
                    ("subject_seed", subject_seed),
                    ("noise_seed", noise_seed),
                ]
                entries.append(("", x, f"{split}-{subject:03d}", [], meta))
        options = flow_synthetic_options(block, self.venc, encoding_scheme, split)
        self._core = native.DatasetIndex(FAMILY, entries, options)

    def _subject_seed(self, subject: int) -> int:
        return self.plan.stream(SeedStream.FLOW_SYNTHETIC, self.split, subject)

    def split_records(self) -> list[dict[str, Any]]:
        """One record per item, keyed on its phantom's seed (SPEC-LIFECYCLE-001 I10)."""
        seeds = [self._subject_seed(subject) for subject in range(self.n_subjects)]
        return [
            {"synthetic_seed": seed, "file_id": f"flow_seed{seed}_x{x}"}
            for seed in seeds
            for x in range(int(self.block.grid[0]))
        ]

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        return self._core.get(index, ScalarImage, _Fields, read_nifti)


__all__ = ["FlowSyntheticDataset"]
