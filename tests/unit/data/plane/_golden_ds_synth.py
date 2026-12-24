"""``datasets`` goldens of the generated sources: ``DarcyDataset`` / ``make_pde_dataset``,
``BurgersDataset`` and ``SyntheticDataset``. Their owners draw from another generator, so the owner
check (``test_golden_ds_owner.py``) is the parity files' contract: keys, shapes, dtypes, affines,
aliasing, and for Darcy the owner's discrete solve. The PDE goldens record that contract and the
error text, not the values: those are compared in distribution (``datasets/test_burgers.py``,
``test_darcy.py``), as Rust draws them from another generator than the owner."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tests.unit.data.plane._golden_common import error
from tests.unit.data.plane._golden_ds_common import MODES, item_view, precision, read_all

DARCY_OPTIONS = [("resolution", 8), ("length_scale", 0.2), ("smoothness", 4.0), ("f_const", 1.0),
                 ("run_seed", 0), ("split", "train"), ("precision", "single"),
                 ("compute", None)]  # fmt: skip
BURGERS_OPTIONS = [("resolution", 16), ("length_scale", 0.05), ("smoothness", 4.0), ("nu", 1e-3),
                   ("final_time", 1.0), ("n_steps", 500), ("run_seed", 0), ("split", "train"),
                   ("precision", "single"), ("compute", None)]  # fmt: skip
#: The run seed and split of the PDE goldens.
SEEDS = {"run_seed": 3, "split": "train"}
#: (n, patch) of the synthetic split
SYNTH_CASES = ((10, (6, 5, 2)), (1, (4, 4)), (3, None))


def synth_data(n=10, patch=(6, 5, 2)):
    sampling = SimpleNamespace(num_synthetic_samples=n, patch_size=patch and list(patch))
    return SimpleNamespace(sampling=sampling)


def synth_plane(data, side):
    from spectramr.data.plane.datasets.synthetic import SyntheticDataset
    from spectramr.data.plane_spec.synthetic_options import synthetic_split

    split = synthetic_split(data)
    return SyntheticDataset(split[side], split["patch"])


def contract(v):
    """``v`` with each tensor as its dtype and shape: the contract of a generated item, whose
    values the distribution tests own."""
    if isinstance(v, torch.Tensor):
        return ["T", str(v.dtype), tuple(v.shape)]
    if isinstance(v, list | tuple):
        return type(v)(contract(x) for x in v)
    if isinstance(v, dict):
        return {k: contract(x) for k, x in v.items()}
    return v


def _darcy() -> list:
    import spectramr_io as native

    from spectramr.data.plane.datasets import darcy as D

    outs = [read_all(D.make_pde_dataset("darcy_2d", 2, 12, length_scale=0.2, **SEEDS))]
    outs += [read_all(D.DarcyDataset(n_samples=2, resolution=8, run_seed=3, split="val"))]
    outs += [type(D.make_pde_dataset("burgers_1d", 1, 8, **SEEDS)).__name__]
    outs += [error(lambda: D.make_pde_dataset("heat", 1, 8, **SEEDS))]
    bad = [[*DARCY_OPTIONS, ("forcing", 1.0)], [("resolution", 2), *DARCY_OPTIONS[1:]]]
    bad += [[*DARCY_OPTIONS, ("seed_offset", 0)]]
    outs += [error(lambda o=o: native.DatasetIndex("pde_darcy", [], o)) for o in bad]
    return contract(outs)


def _burgers() -> list:
    import spectramr_io as native

    from spectramr.data.plane.datasets.burgers import BurgersDataset as B

    outs = [read_all(B(n_samples=3, resolution=32, **SEEDS))]
    outs += [read_all(B(2, 16, **SEEDS)), read_all(B(2, 16, run_seed=3, split="val"))]
    outs += [item_view(B(2, 16, **SEEDS)[-1]), error(lambda: B(2, 16, **SEEDS)[2])]
    with precision("double"):
        outs.append(item_view(B(n_samples=1, resolution=16, **SEEDS)[0]))
    outs += [
        error(lambda: B(1, 319, **SEEDS)),
        error(lambda: B(1, 256, run_seed=0, split="train")[0]),
    ]
    typed = [(k, 1 if k == "nu" else v) for k, v in BURGERS_OPTIONS]
    bad = [[*BURGERS_OPTIONS, ("viscosity", 1.0)], typed, [*BURGERS_OPTIONS, ("seed_offset", 0)]]
    outs += [error(lambda o=o: native.DatasetIndex("pde_burgers", [], o)) for o in bad]
    return contract(outs)


def _synthetic() -> list:
    from spectramr.data.plane.datasets.synthetic import SyntheticDataset
    from spectramr.data.plane.draws import draw_scope

    outs = []
    for mode in MODES:
        with precision(mode):
            for n, patch in SYNTH_CASES:
                for side in ("train", "val"):
                    ds = synth_plane(synth_data(n, patch), side)
                    items = []
                    for i in range(len(ds)):
                        with draw_scope(i, pass_index=0, seed=11):
                            items.append(item_view(ds[i]))
                    outs += [ds.split_records(), items]
    ds = SyntheticDataset(range(3), (8, 8, 1))
    for i, p, seed in ((0, 0, 3), (0, 4, 3), (1, 0, 3), (0, 0, 4)):
        with draw_scope(i, pass_index=p, seed=seed):
            outs.append(item_view(ds[i]))
    outs.append(error(lambda: SyntheticDataset(range(2), (4, 4, 1))[0]))
    return outs


CASES = {"darcy": _darcy, "burgers": _burgers, "synthetic": _synthetic}
