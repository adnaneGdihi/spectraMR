"""``datasets`` goldens of ``ContrastAwarePairedDataset`` and ``UnpairedDomainDataset`` over synthetic
NIfTI pairs in every precision mode. The unpaired B draw is keyed by a literal draw scope.
``test_golden_ds_owner3.py`` reads the same files through the owners, with the owner's B draw
injected."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from tests.unit.data.plane._golden_common import error, view
from tests.unit.data.plane._golden_ds_common import MODES, precision, read_all
from tests.unit.data.plane._golden_ds_files import NII_FILES, nii
from tests.unit.data.plane._golden_ds_nifti import FR_NAMES
from tests.utils import nifti_fixture

DIRECTIONS = ("ulf_to_hf", "hf_to_ulf")
NAN = (1, 2, 4)
UNPAIRED_SCOPE = {"pass_index": 1, "seed": 7}


def contrasts():
    from spectramr.data.plane.datasets.contrast_aware import ContrastConfig

    return {"input_contrast": ContrastConfig(name="ULF", keywords=["64mt"]),
            "target_contrast": ContrastConfig(name="HF", keywords=["3t"])}  # fmt: skip


def pair_index(root, unpaired: bool = False, nan: tuple[int, ...] = ()) -> list[dict]:
    root, out = Path(root), []
    for n, (name, (shape, dtype, scale)) in enumerate(zip(FR_NAMES, NII_FILES, strict=True)):
        rec = {
            "primary_path": nii(root / f"64mt_{name}", shape, dtype, scale, n),
            "target_path": nii(root / f"3t_{name}", shape, dtype, scale, 10 + n),
            "subject_id": f"s{n}",
            "input_field": 0.064,
            "metadata": {"field_strength_target": "3T"},
        }
        if n in nan:
            x = np.full(shape, np.nan, np.float32)
            nifti_fixture.save(nifti_fixture.Nifti1Image(x, np.eye(4)), rec["primary_path" if n % 2 else "target_path"])
        if n % 3 == 0:
            rec["file_id"] = f"id{n}"
        if unpaired and n == 2:
            rec.pop("target_path")
        out.append(rec)
    return out


def _contrast_aware() -> list:
    from spectramr.data.plane.datasets.contrast_aware import ContrastAwarePairedDataset as C

    kw, outs = contrasts(), []
    for mode in MODES:
        for direction in DIRECTIONS:
            with tempfile.TemporaryDirectory() as root, precision(mode):
                ds = C(pair_index(root), bidirectional_mode=direction, **kw)
                outs += [read_all(ds, root), len(ds.dry_iter())]
    for expose in (False, True):
        with tempfile.TemporaryDirectory() as root:
            index = pair_index(root, unpaired=True)
            ds = C(index, allow_unpaired=True, expose_field_strength_pair=expose, **kw)
            outs += [
                read_all(ds, root),
                error(lambda i=index: C(i, **kw)[2]).replace(root, "<tmp>"),
            ]
    for skip in (True, False):
        with tempfile.TemporaryDirectory() as root:
            outs.append(read_all(C(pair_index(root, nan=NAN), skip_nan_samples=skip, **kw), root))
    with tempfile.TemporaryDirectory() as root:
        ds = C(pair_index(root, nan=tuple(range(len(FR_NAMES)))), max_skip_attempts=3, **kw)
        outs.append(error(lambda: ds[0]).replace(root, "<tmp>"))
    outs += [error(lambda m=m: C([], bidirectional_mode=m, **kw)) for m in ("auto", "hf_to_hf")]
    outs.append(error(lambda: C([], io_strategy="fastmri_h5", **kw)))
    outs.append(error(lambda: C([{"primary_path": "/x/a.nii", "target_path": "/x/b.mha"}], **kw)))
    return outs


def unpaired_served(ds, idx: int, **scope) -> list:
    """The plane item under the literal scope ``s<idx>`` and the B entry it drew."""
    from spectramr.data import plane as P
    from spectramr.data.plane.draws import draw_scope

    with draw_scope(f"s{idx}", **scope):
        core = ds._core.get(idx % len(ds), P.ScalarImage, P.Subject, lambda *a: None)
        return [ds[idx], core["b_entry"]]


def _unpaired() -> list:
    from spectramr.data.plane.datasets.unpaired import UnpairedDomainDataset as U

    kw, outs = contrasts(), []
    for mode in MODES:
        with tempfile.TemporaryDirectory() as root, precision(mode):
            ds = U(pair_index(root), expose_field_strength_pair=True, **kw)
            served = [unpaired_served(ds, i, **UNPAIRED_SCOPE) for i in range(len(ds) + 2)]
            outs += [view([ds.a_pool, ds.b_pool], root), view(served, root)]
    with tempfile.TemporaryDirectory() as root:
        ds = U(pair_index(root, nan=(1,)), **kw)
        outs += [
            view(unpaired_served(ds, 1, seed=3), root),
            error(lambda: ds[0]).replace(root, "<tmp>"),
        ]
    with tempfile.TemporaryDirectory() as root:
        index = pair_index(root)
        no_b = [{k: v for k, v in r.items() if k != "target_path"} for r in index]
        odd = [dict(index[0], primary_path=str(Path(root) / "x_64mt.npy")), *index[1:]]
        calls = (lambda: U(index, exclude_subjects=["s0"], **kw), lambda: U(no_b, **kw),
                 lambda: U(index, io_strategy="dicom", **kw), lambda: U(odd, **kw))  # fmt: skip
        outs += [error(f).replace(root, "<tmp>") for f in calls]
    return outs


CASES = {"contrast_aware": _contrast_aware, "unpaired": _unpaired}
