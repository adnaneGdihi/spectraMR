"""``datasets`` golden of ``BartKspaceDataset`` over synthetic Cartesian ``.cfl``/``.hdr`` pairs in
every precision mode, with the error texts. The owner comparison is ``kspace`` bitwise and the
recon and ``b1_map`` within the parity tolerances (``test_golden_ds_owner4.py``)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from tests.unit.data.plane._golden_common import error
from tests.unit.data.plane._golden_ds_common import MODES, precision, read_all

BART_CASES = {
    "dam": (
        (8, 6, 1, 3, 1, 1, 1, 1, 1, 1, 1, 2),
        {"coil": 3, "flip": 11, "readout": 0, "phase": 1},
    ),
    "odd_single_coil": ((5, 7), {"readout": 0, "phase": 1}),
    "echo": ((6, 4, 2, 1, 1, 3), {"coil": 2, "echo": 5, "readout": 0, "phase": 1}),
}


def bart_write(directory, name, shape, seed) -> str:
    rng = np.random.default_rng(seed)
    arr = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    directory = Path(directory)
    (directory / f"{name}.hdr").write_text("# Dimensions\n" + " ".join(map(str, shape)) + "\n")
    arr.flatten(order="F").tofile(directory / f"{name}.cfl")
    return str(directory / name)


def bart_config(dim_map, **kw):
    from spectramr.config.schemas.data import BartConfigSchema

    return BartConfigSchema(enabled=True, bart_dim_map=dim_map, sampling="cartesian", **kw)


def bart_kw(case: str) -> dict:
    return {"b1_from_dam": True, "b1_nominal_flip_deg": 60.0} if case == "dam" else {}


def bart_index(root, case: str, n: int = 2) -> list[str]:
    shape = BART_CASES[case][0]
    return [bart_write(root, f"{case}_{i}", shape, i) for i in range(n)]


def bart_errors(root) -> list[tuple[str, type, list]]:
    """(name, exception, index) of the missing, short and unmapped-dim pairs."""
    shape = BART_CASES["dam"][0]
    bart_write(root, "wide", (8, 6, 2, 3, 1, 1, 1, 1, 1, 1, 1, 2), 0)
    bart_write(root, "short", shape, 1)
    with open(Path(root) / "short.cfl", "r+b") as f:
        f.truncate(8 * (int(np.prod(shape)) - 1))
    return [
        (n, e, [str(Path(root) / n)])
        for n, e in (("wide", ValueError), ("short", ValueError), ("gone", OSError))
    ]


def bart_canonical():
    dim_map = BART_CASES["dam"][1]
    return bart_config({r: dim_map[r] for r in ("coil", "flip", "readout", "phase")})


def _bart() -> list:
    from spectramr.config.schemas.data import BartConfigSchema
    from spectramr.data.plane.datasets.bart import BartKspaceDataset as B

    outs = []
    for mode in MODES:
        for case, (_shape, dim_map) in BART_CASES.items():
            with tempfile.TemporaryDirectory() as root, precision(mode):
                ds = B(bart_index(root, case), bart_config(dim_map, **bart_kw(case)))
                outs += [read_all(ds, root), len(ds.dry_iter())]
    with tempfile.TemporaryDirectory() as root:
        for _name, _exc, index in bart_errors(root):
            outs.append(error(lambda i=index: B(i, bart_canonical())[0]).replace(root, "<tmp>"))
    outs.append(error(lambda: B([], BartConfigSchema(enabled=False))))
    return outs


CASES = {"bart": _bart}
