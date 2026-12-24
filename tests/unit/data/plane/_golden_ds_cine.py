"""``datasets`` golden of ``CineMRIDataset`` over synthetic NIfTI, ``.npy`` and ``.pt`` volumes, every
frame axis, sibling and self targets, in every precision mode, with the refusal texts.
``test_golden_ds_owner3.py`` reads the same files through the owner."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from tests.unit.data.plane._golden_common import error, view
from tests.unit.data.plane._golden_ds_common import MODES, precision, read_all
from tests.unit.data.plane._golden_ds_files import nii

CINE_SHAPE = (6, 5, 4, 3)
CINE_VOLUMES = (
    ("a.nii", np.int16, None),
    ("b.nii.gz", np.int16, (0.5, 2.0)),
    ("c.nii", np.float64, None),
    ("d.nii.gz", np.complex64, None),
    ("e.npy", np.float32, None),
    ("f.npy", np.int16, None),
    ("g.npy", np.float64, None),
    ("h.pt", torch.float32, None),
    ("i.pt", torch.float64, None),
    ("j.pt", torch.int16, None),
)
CINE_AXES = (0, 1, 2, 3)
CINE_SOURCES = ("sibling", "self")


def cine_write(path, dtype, scale, seed, shape=CINE_SHAPE) -> str:
    path = Path(path)
    x = np.random.default_rng(seed).standard_normal(shape) * 40 + 60
    if path.suffix == ".npy":
        np.save(path, x.astype(dtype))
    elif path.suffix == ".pt":
        torch.save(torch.from_numpy(x).to(dtype), path)
    else:
        nii(path, shape, dtype, scale, seed)
    return str(path)


def cine_index(root, sibling: bool) -> list[dict]:
    out = []
    for n, (name, dtype, scale) in enumerate(CINE_VOLUMES):
        stem, ext = name.split(".", 1)
        rec = {"path": cine_write(Path(root) / name, dtype, scale, n)}
        if sibling:
            rec["target_path"] = cine_write(Path(root) / f"{stem}_gt.{ext}", dtype, scale, 10 + n)
        if n % 3 == 0:
            rec.update(subject_id=f"s{n}", file_id=f"id{n}")
        out.append(rec)
    return out


def cine_config(source: str, axis: int = 3, total: int | None = None):
    from spectramr.config.schemas.data import TemporalConfigSchema

    suffix = {"target_suffix": "_gt.nii.gz"} if source == "sibling" else {}
    return TemporalConfigSchema(
        enabled=True, target_source=source, frame_axis=axis, total_frames=total, **suffix
    )


def cine_refusals(root) -> list[tuple[type, list, object]]:
    """(exception, records, config) of the owner's refusals, files written under ``root``."""
    root = Path(root)
    vol = cine_write(root / "v.nii.gz", np.float32, None, 0)
    flat = cine_write(root / "flat.npy", np.float32, None, 0, (6, 5, 4))
    np.save(root / "z.npy", np.ones(CINE_SHAPE, np.complex64))
    return [
        (ValueError, [{"path": vol}], cine_config("self", 3, total=4)),
        (ValueError, [{"path": flat}], cine_config("self")),
        (ValueError, [{"path": str(root / "v.mha")}], cine_config("self")),
        (ValueError, [{"path": vol}], cine_config("sibling")),
        (ValueError, [{"path": vol, "target_path": flat}], cine_config("sibling")),
        (TypeError, [{"path": str(root / "z.npy")}], cine_config("self")),
    ]


def _cine() -> list:
    from spectramr.config.schemas.data import TemporalConfigSchema
    from spectramr.data.plane.datasets.cine import CineMRIDataset as C

    outs = []
    for mode in MODES:
        for axis in CINE_AXES:
            for source in CINE_SOURCES:
                with tempfile.TemporaryDirectory() as root, precision(mode):
                    ds = C(cine_index(root, source == "sibling"), cine_config(source, axis))
                    keys = [list(s.keys()) for s in ds.dry_iter()]
                    outs += [read_all(ds, root), keys]
    with tempfile.TemporaryDirectory() as root:
        for _exc, records, cfg in cine_refusals(root):
            outs.append(error(lambda r=records, c=cfg: C(r, c)[0]).replace(root, "<tmp>"))
        ds = C([{"path": str(Path(root) / "absent.nii")}], cine_config("self"))
        outs.append(error(lambda: ds[0]).replace(root, "<tmp>"))
    outs.append(error(lambda: C([], TemporalConfigSchema(enabled=False))))
    outs.append(view(C([], cine_config("sibling", 1, total=3)).digest))
    return outs


CASES = {"cine": _cine}
