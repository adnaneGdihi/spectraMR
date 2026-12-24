"""``datasets`` goldens of ``QuantitativeMapDataset`` (NIfTI, ``.npy``, ``.pt``, 2-D volumes, both
``units``) and ``PreprocessedMRIDataset`` (every task and output domain, ``.pt`` and HDF5 k-space,
coil maps, statistics) over synthetic files in every precision mode, with the refusal texts.
``test_golden_ds_owner4.py`` reads the same files through the owners."""

from __future__ import annotations

import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

from tests.unit.data.plane._golden_common import attempt, error, view
from tests.unit.data.plane._golden_ds_common import MODES, item_view, precision
from tests.unit.data.plane._golden_ds_files import nii
from tests.utils import h5_fixture as h5fx


# --- QuantitativeMapDataset -----------------------------------------------------------------
def q_write(path, dtype, seed: int, shape=(6, 5, 4), scale=None) -> str:
    path = Path(path)
    x = np.random.default_rng(seed).standard_normal(shape) * 40 + 60
    if path.suffix == ".npy":
        np.save(path, x.astype(dtype))
    elif path.suffix == ".pt":
        torch.save(torch.from_numpy(x).to(dtype), path)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nii(path, shape, dtype, scale, seed)
    return str(path)


def q_index(root, scaled: bool) -> list[dict]:
    def w(name, dtype, seed, **kw):
        return q_write(Path(root) / name, dtype, seed, **kw)

    flat = (6, 5)
    return [
        {"input_paths": [w("a.nii", np.int16, 0), w("b.nii.gz", np.int16, 1, scale=(0.5, 2.0) if scaled else None),
                         w("c.npy", np.float32, 2), w("d.pt", torch.float64, 3)],
         "map_paths": {"t1": w("e.nii", np.float64, 4), "pd": w("f.npy", np.int16, 5)}},
        {"input_paths": [w("g.nii", np.int32, 6), w("h.pt", torch.int16, 7)],
         "map_paths": {"t1": w("i.nii.gz", np.uint8, 8), "pd": w("j.pt", torch.float32, 9)},
         "subject_id": "s1", "file_id": "id1"},
        {"input_paths": [w("k.npy", np.float64, 10, shape=flat)],
         "map_paths": {"t1": w("l.nii", np.float32, 11, shape=flat), "pd": w("m.npy", np.float32, 12, shape=flat)}},
    ]  # fmt: skip


def q_config(units: str = "physical", maps=("t1", "pd")):
    from spectramr.config.schemas.data import QuantitativeConfigSchema

    return QuantitativeConfigSchema(
        enabled=True, target_maps=list(maps), units=units, input_source="contrasts"
    )


def q_refusals(root) -> list[tuple[type, list]]:
    vol = q_write(Path(root) / "v.nii.gz", np.float32, 0)
    odd = str(Path(root) / "v.mha")
    return [
        (ValueError, [{"input_paths": [], "map_paths": {"t1": vol, "pd": vol}}]),
        (KeyError, [{"input_paths": [vol], "map_paths": {"t1": vol}}]),
        (ValueError, [{"input_paths": [odd], "map_paths": {"t1": vol, "pd": vol}}]),
    ]


def _quantitative() -> list:
    from spectramr.data.plane.datasets.quantitative import QuantitativeMapDataset as Q

    outs = []
    for mode in MODES:
        for units in ("physical", "normalized"):
            with tempfile.TemporaryDirectory() as root, precision(mode):
                ds = Q(q_index(root, scaled=mode in ("single", "header")), q_config(units))
                items = [attempt(lambda i=i, ds=ds: item_view(ds[i], root)) for i in range(len(ds))]
                items = view(items, root)
                keys = [list(s.keys()) for s in ds.dry_iter()]
                outs += [view(ds.split_records(), root), keys, items]
    for mode in ("double", "half"):
        with tempfile.TemporaryDirectory() as root, precision(mode):
            scaled = q_index(root, True)[:1]
            outs.append(view(attempt(lambda r=scaled: item_view(Q(r, q_config())[0], root)), root))
    with tempfile.TemporaryDirectory() as root:
        for _exc, records in q_refusals(root):
            outs.append(error(lambda r=records: Q(r, q_config())[0]).replace(root, "<tmp>"))
        vol = q_write(Path(root) / "v.nii.gz", np.float32, 0)
        flat = q_write(Path(root) / "flat.npy", np.float32, 1, shape=(6, 5))
        mixed = {"input_paths": [vol, flat], "map_paths": {"t1": vol, "pd": vol}}
        source = {"input_paths": [vol, flat], "map_paths": {"t1": vol, "pd": flat}}
        outs.append(error(lambda: Q([mixed], q_config())[0]).replace(root, "<tmp>"))
        outs.append(error(lambda: Q([source], q_config())).replace(root, "<tmp>"))
    outs.append(Q([], q_config("normalized")).digest)
    return outs


# --- PreprocessedMRIDataset -----------------------------------------------------------------
PP_IDS = ("sub-01_64mT_T1w", "sub-02_3T_FLAIR", "sub-03")
PP_CASES = (
    {},
    {"task_type": "super_resolution"},
    {"task_type": "denoising"},
    {"task_type": "kspace_generation", "output_domain": "kspace_complex"},
    {"output_domain": "kspace_2ch"},
    {"task_type": "kspace_generation", "output_domain": "kspace_2ch"},
    {"input_artifact": "rss_pt", "target_artifact": "nifti_reconstructed"},
    {"input_artifact": "rss_pt", "output_domain": "graph", "graph_type": "grid_4"},
    {"load_coil_sensitivity": False, "split": "val", "validation_split": 0.4, "split_seed": 0},
    {"split": "train", "validation_split": 0.4, "max_samples": 1, "split_seed": 0},
)
PP_REFUSALS = (
    {"output_domain": "graph"},
    {"output_domain": "image", "graph_type": "grid_8"},
    {"task_type": "super_resolution", "output_domain": "kspace_2ch"},
    {"task_type": "nope"},
    {"input_artifact": "missing_dir"},
)


def _complex(g, *shape) -> torch.Tensor:
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def pp_corpus(root, scaled: bool = False, kspace: str = ".pt") -> Path:
    root, g = Path(root), torch.Generator().manual_seed(0)
    for d in ("kspace", "nifti_reconstructed", "coil_sensitivity", "statistics", "rss_pt"):
        (root / d).mkdir(parents=True, exist_ok=True)
    stored = [(3, 6, 5), (2, 4, 6, 5), (6, 5)]
    for n, sid in enumerate(PP_IDS):
        k = _complex(g, *stored[n])
        if kspace == ".h5":
            with h5fx.File(root / "kspace" / f"{sid}.h5", "w") as f:
                f["kspace"] = k.numpy()
        else:
            torch.save(k, root / "kspace" / f"{sid}_compressed.pt")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nii(root / "nifti_reconstructed" / f"{sid}_rss.nii.gz", (6, 5, 3 + n)[: 3 - (n == 2)],
                [np.int16, np.float64, np.uint8][n], (0.5, 2.0) if scaled and n == 0 else None, n)  # fmt: skip
        rss = [torch.rand(2, 6, 5, generator=g), torch.rand(6, 5, generator=g) * 9]
        if n < 2:
            torch.save(rss[n].double() if n else rss[n], root / "rss_pt" / f"{sid}.pt")
        else:
            np.save(root / "rss_pt" / f"{sid}.npy", rss[0].numpy().astype(np.float16))
        if n != 1:
            torch.save(_complex(g, 4, 6, 5), root / "coil_sensitivity" / f"{sid}_coil_maps.pt")
        stats = {"mean": 0.5 + n, "p99": [1, 2.5], "name": sid, "ok": True, "n": None}
        (root / "statistics" / f"{sid}_stats.json").write_text(json.dumps(stats))
    return root


def _pp_read(ds, root) -> list:
    return [view(ds.split_records(), root), view(ds.get_statistics(), root), len(ds.dry_iter()),
            [item_view(ds[i], root) for i in range(len(ds))]]  # fmt: skip


def _preprocessed() -> list:
    from spectramr.data.plane.datasets.preprocessed import PreprocessedMRIDataset as P

    outs = []
    for mode in MODES:
        for kw in PP_CASES:
            with tempfile.TemporaryDirectory() as root, precision(mode):
                outs.append(
                    _pp_read(
                        P(pp_corpus(root, scaled=mode != "double"), load_statistics=True, **kw),
                        root,
                    )
                )
        with tempfile.TemporaryDirectory() as root, precision(mode):
            outs.append(
                _pp_read(P(pp_corpus(root, kspace=".h5"), output_domain="kspace_complex"), root)
            )
    with tempfile.TemporaryDirectory() as root:
        ds = P(pp_corpus(root, scaled=True), task_type="super_resolution", output_domain="graph")
        outs.append([view(ds[i]["graph"]) for i in range(len(ds))])
    with tempfile.TemporaryDirectory() as root:
        pp_corpus(root)
        outs += [error(lambda kw=kw: P(root, **kw)).replace(root, "<tmp>") for kw in PP_REFUSALS]
        kw = {
            "task_type": "super_resolution",
            "output_domain": "graph",
            "graph_type": "patch_graph",
        }
        outs.append(error(lambda: P(root, **kw)[0]).replace(root, "<tmp>"))
        torch.save(torch.zeros(3, 6, 5), Path(root) / "kspace" / "sub-01_64mT_T1w_compressed.pt")
        outs.append(
            error(lambda: P(root, output_domain="kspace_complex")[0]).replace(root, "<tmp>")
        )
        torch.save(
            torch.zeros(1, 1, 3, 6, 5, dtype=torch.complex64),
            Path(root) / "kspace" / "sub-01_64mT_T1w_compressed.pt",
        )
        outs.append(error(lambda: P(root)[0]).replace(root, "<tmp>"))
    with tempfile.TemporaryDirectory() as root, precision("double"):
        pp_corpus(root, scaled=True)
        outs.append(error(lambda: P(root, task_type="super_resolution")[0]).replace(root, "<tmp>"))
        (Path(root) / "statistics" / "sub-01_64mT_T1w_stats.json").write_text("{not json")
        outs.append(error(lambda: P(root, load_statistics=True)).replace(root, "<tmp>"))
    return outs


CASES = {"quantitative": _quantitative, "preprocessed": _preprocessed}
