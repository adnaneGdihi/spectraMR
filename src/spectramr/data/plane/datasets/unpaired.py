"""``UnpairedDomainDataset`` on the plane: the owner's constructor over a Rust index and item core
(``spectramr_io/.../datasets/unpaired.rs``, kind ``volume``, ``layout="unpaired"``, row 5's NIfTI
read).

The shell builds the two pools with the owner's ``_build_pools`` and logs the builder's keyword
warnings once per file at construction (the owner logs them per item). Rust walks domain A from
``idx % len(A)``, draws one domain-B record per attempt and reads both whole as
``NiftiStrategy.load`` does (identity affines); a NaN in either moves A on, up to
``max_skip_attempts``. The B draw is keyed on the draw scope's root and pass and the item index
(op ``unpaired.domain_b``, attempt ``k`` its ``k``-th draw), so it is equal to the owner's
``random.Random(worker seed)`` draw in distribution only; outside a ``draw_scope`` the item raises.
With a transform each side is transformed as the owner's single-side subject; domain B's under
the sub-scope ``<sample>|domain_b``, so the two sides do not repeat one draw sequence. A
non-``nifti`` ``io_strategy`` or a non-NIfTI file raises ``NotImplementedError`` by name.
Equivalence given the draw: bitwise.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from spectramr.data.batch_fields import PAIR_MARKER
from spectramr.data.encodings import read_nifti
from spectramr.data.index.contrast_records import ContrastConfig, build_unpaired_pools
from spectramr.data.index.field_strength_pair import stamp_field_strength_pair
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._source import dataset_index, refuse
from spectramr.data.plane.draws import draw_scope, scope_seed, stage_key
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.dataset_options import unpaired_options
from spectramr.data.precision import active_precision
from spectramr.data.staging.plane_sources import UNPAIRED_TRAINING

logger = logging.getLogger(__name__)
SOURCE = UNPAIRED_TRAINING
_SUFFIXES = (".nii", ".nii.gz")


def _domain_b_scope() -> Any:
    """The active draw scope moved to sample ``<sample>|domain_b``; none open: nothing to move."""
    key = stage_key()
    if key is None:
        return nullcontext()
    return draw_scope(f"{key[2]}|domain_b", pass_index=key[1], seed=scope_seed())


class UnpairedDomainDataset(torch.utils.data.Dataset):
    """Yield ``Subject(input=<domain A>, target=<domain B>)`` with no pairing."""

    def __init__(
        self,
        index: list[dict],
        input_contrast: ContrastConfig,
        target_contrast: ContrastConfig,
        transform: Any = None,
        *,
        disjoint_subjects: bool = False,
        exclude_subjects: Iterable[str] = (),
        io_strategy: str = "nifti",
        max_skip_attempts: int = 10,
        expose_field_strength_pair: bool = False,
    ):
        self.transform = transform
        self.expose_field_strength_pair = expose_field_strength_pair
        self.max_skip_attempts = max_skip_attempts
        self.input_contrast, self.target_contrast = input_contrast, target_contrast
        if io_strategy != "nifti":
            refuse(SOURCE, [("io_strategy", io_strategy)])
        self.a_pool, self.b_pool = build_unpaired_pools(
            index, disjoint_subjects, {str(s) for s in exclude_subjects}
        )
        paths = [str(r["primary_path"]) for r in self.a_pool]
        paths += [str(r["target_path"]) for r in self.b_pool]
        odd = [p for p in paths if not p.endswith(_SUFFIXES)]
        refuse(SOURCE, [("file_format", Path(odd[0]).suffix)] if odd else [])
        self._warn_contrast(paths[: len(self.a_pool)], input_contrast)
        self._warn_contrast(paths[len(self.a_pool) :], target_contrast)
        entries = [(p, None, "a", [], []) for p in paths[: len(self.a_pool)]]
        entries += [(p, None, "b", [], []) for p in paths[len(self.a_pool) :]]
        options = unpaired_options(
            max_skip_attempts=max_skip_attempts, precision=active_precision()
        )
        self._core = dataset_index(SOURCE, entries, options)
        logger.info(
            "[UnpairedDomainDataset] A pool=%d records, B pool=%d records, disjoint_subjects=%s",
            len(self.a_pool),
            len(self.b_pool),
            disjoint_subjects,
        )

    @staticmethod
    def _warn_contrast(paths: list[str], contrast: ContrastConfig) -> None:
        """The builder's warning for a file whose name carries none of the contrast's keywords."""
        for path in paths:
            name = Path(path).name.lower()
            if not any(k.lower() in name for k in contrast.keywords):
                logger.warning(
                    f"Input file {Path(path).name} does not match expected contrast "
                    f"{contrast.name} (keywords: {contrast.keywords})"
                )

    @classmethod
    def refuse_unbuilt(cls, **kwargs: Any) -> None:
        """Raise what building this split would raise: the pool checks; no file is read."""
        bound = inspect.signature(cls.__init__).bind(None, **kwargs)
        bound.apply_defaults()
        args = bound.arguments
        exclude = {str(s) for s in args["exclude_subjects"]}
        build_unpaired_pools(args["index"], args["disjoint_subjects"], exclude)

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def __len__(self) -> int:
        return len(self.a_pool)

    def _side(self, image: Any, path: str, contrast: ContrastConfig, file_id: Any) -> Subject:
        return Subject(input=image, input_contrast=contrast.name, input_path=path, file_id=file_id)

    def __getitem__(self, idx: int) -> Subject:
        notes: list[str] = []
        item = self._core.get(idx % len(self), ScalarImage, Subject, read_nifti, notes.extend)
        for note in notes:
            logger.warning(note)
        a_rec, b_rec = self.a_pool[item["a_entry"]], self.b_pool[item["b_entry"]]
        a_image, b_image = item["input"], item["target"]
        if self.transform is not None:
            a_path, b_path = str(a_rec["primary_path"]), str(b_rec["target_path"])
            a_id = a_rec.get("file_id", Path(a_path).stem)
            a_side = call_fresh(
                self.transform, self._side(a_image, a_path, self.input_contrast, a_id)
            )
            b_side = self._side(b_image, b_path, self.target_contrast, Path(b_path).stem)
            with _domain_b_scope():
                b_side = call_fresh(self.transform, b_side)
            a_image, b_image = a_side["input"], b_side["input"]
        out = Subject(input=a_image, target=b_image)
        if self.transform is not None and PAIR_MARKER in a_side:
            sides = (("input", a_side), ("target", b_side))
            out[PAIR_MARKER] = ",".join(
                k for k, side in sides if "input" in side[PAIR_MARKER].split(",")
            )
        if self.expose_field_strength_pair:
            stamp_field_strength_pair(out, a_rec, b_rec)
        return out
