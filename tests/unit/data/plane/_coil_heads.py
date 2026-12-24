"""Datasets with a coil head over small synthetic files, for the deferral tests."""

import numpy as np
import torch

from spectramr.core.native_extension import spectramr_io
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.data.plane.datasets.universal import UniversalMRIDataset
from tests.utils import h5_fixture as h5fx

HAS_DEFER = hasattr(spectramr_io._native, "dataset_defer_coil_head")
S, C, H, W = 6, 4, 24, 20


def files(tmp_path, contrasts=("T1", "T2"), patients=5, reps=3):
    out = []
    for p in range(patients):
        for contrast in contrasts:
            for r in range(1, reps + 1):
                g = np.random.default_rng(len(out))
                k = g.standard_normal((S, C, H, W)) + 1j * g.standard_normal((S, C, H, W))
                k[..., ::5] = 0  # columns nobody acquired, for the support label
                out.append(tmp_path / f"10{p:02d}_{contrast}{r:02d}.h5")
                if out[-1].exists():
                    continue
                with h5fx.File(out[-1], "w") as f:
                    f["kspace"] = k.astype(np.complex64)
    return out


def m4raw(tmp_path, transform=None, *, contrasts=("T1",), **options):
    options = {"single_contrast": True, "coil_processing_mode": "rss", **options}
    return M4RawRepetitionDataset(files(tmp_path, contrasts), transform=transform, **options)


def fastmri(tmp_path, transform=None, *, mode="rss", sliced=False, **options):
    records = []
    for path in files(tmp_path, ("T1",), reps=1):
        one = {"primary_path": str(path), "file_id": path.stem, "contrast": "T1"}
        records += [dict(one, slice_index=s) for s in range(S)] if sliced else [one]
    options = {"load_sensitivity": False, **options}
    return UniversalMRIDataset(records, transform=transform, coil_processing_mode=mode, **options)


SAME = {"target_mode": "same_repetition"}
SPLIT = {"single_contrast": False, "contrasts": ("T1", "T2")}
#: Every layout a deferred head meets: the source, its options.
CASES = {
    "fastmri rss": (fastmri, {}),
    "fastmri rss slices": (fastmri, {"sliced": True}),
    "fastmri rss_image": (fastmri, {"mode": "rss_image"}),
    "fastmri flatten": (fastmri, {"mode": "flatten"}),
    "fastmri magnitude": (fastmri, {"mode": "magnitude"}),
    "m4raw mean": (m4raw, {}),
    "m4raw slices": (m4raw, {"slice_level_records": True}),
    "m4raw one buffer": (m4raw, SAME),
    "m4raw drawn": (m4raw, {**SAME, "input_repetition": "random", "pair_seed": 3}),
    "m4raw support label": (m4raw, {"phase_encode_axis": -1}),
    "m4raw cross stacked": (m4raw, SPLIT),
    "m4raw cross separate": (m4raw, {**SPLIT, "source_layout": "separate"}),
    "m4raw cross per contrast": (m4raw, {**SPLIT, "stacked_combine": "per_contrast"}),
}


def assert_same_item(got, want, tol=0.0):
    """The same entries, extents and affines; values within ``tol`` of the peak."""
    assert set(got) == set(want)
    for key, w in want.items():
        g = got[key]
        if hasattr(w, "affine"):
            assert type(g) is type(w), key
            assert np.array_equal(np.asarray(g.affine), np.asarray(w.affine)), key
            g, w = g.data.cpu(), w.data
        if isinstance(w, torch.Tensor):
            assert (g.dtype, g.shape) == (w.dtype, w.shape), key
            if w.is_floating_point() or w.is_complex():
                assert float((g - w).abs().max()) <= tol * float(w.abs().max()), key
            else:
                assert torch.equal(g, w), key
        else:
            assert g == w, key
