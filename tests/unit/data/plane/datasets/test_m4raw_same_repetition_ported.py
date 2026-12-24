"""``target_mode: same_repetition`` + ``input_repetition: random`` (training) with
``val_target_mode: all_other_reps`` (validation), on synthetic 3- and 2-repetition groups.

CPU only; small H5 files written to ``tmp_path``.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pytest
import torch

from spectramr.data.m4raw.constants import TARGET_ALT_KEY, TARGET_ALT_PRESENT_KEY
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from tests.utils import h5_fixture as h5fx


class _Neighbour(TypedDict, total=False):
    use_repetitions: bool
    single_contrast: bool
    target_mode: str
    n2n_pairing: str


def _write_group(root, stem: str, n: int, *, seed: int, hw=(16, 16)):
    rng = np.random.default_rng(seed)
    files, reps = [], []
    for i in range(n):
        k = (rng.standard_normal((1, 2, *hw)) + 1j * rng.standard_normal((1, 2, *hw))).astype(
            np.complex64
        )
        path = root / f"{stem}{i + 1:02d}.h5"
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=k)
        files.append(path)
        reps.append(torch.from_numpy(k))
    return files, reps


def _as_complex(image) -> torch.Tensor:
    t = image.data.permute(3, 0, 1, 2)
    return torch.complex(t[:, 0::2], t[:, 1::2])


def _train_ds(files, **kw):
    kw.setdefault("pair_seed", 11)
    kw.setdefault("nex_target_exclude_input", True)
    return M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        target_mode="same_repetition",
        input_repetition="random",
        **kw,
    )


def _val_ds(files):
    """The validation twin the instantiator builds for ``val_target_mode: all_other_reps``."""
    return M4RawRepetitionDataset(
        h5_files=files,
        single_contrast=True,
        coil_processing_mode="none",
        target_mode="rep_pair",
        input_repetition="first",
        nex_target_exclude_input=True,
        emit_target_alt=True,
    )


@pytest.fixture
def three_groups(tmp_path):
    files, reps = [], []
    for g in range(3):
        f, r = _write_group(tmp_path, f"p{g}_T1", 3, seed=g)
        files += f
        reps.append(r)
    return files, reps


def _served_rep(subject, reps) -> int:
    """The served repetition; input and target must both be exactly it."""
    inp, tgt = _as_complex(subject["input"]), _as_complex(subject["target"])
    assert torch.equal(inp, tgt)
    (k,) = [i for i, r in enumerate(reps) if torch.equal(inp, r)]
    return k


def test_the_run_seed_is_required(three_groups) -> None:
    with pytest.raises(ValueError, match="pair_seed"):
        _train_ds(three_groups[0], pair_seed=None)


def test_a_single_repetition_group_serves_it_without_a_draw(tmp_path) -> None:
    files, reps = _write_group(tmp_path, "solo_T1", 1, seed=4)
    ds = _train_ds(files)
    assert _served_rep(ds[0], reps) == 0


@pytest.mark.parametrize("n", [3, 2])
def test_validation_scores_repetition_zero_against_every_other(tmp_path, n) -> None:
    files, reps = _write_group(tmp_path, f"v{n}_T1", n, seed=5)
    s = _val_ds(files)[0]
    assert torch.equal(_as_complex(s["input"]), reps[0])
    # Target is repetition 1 up to its global phase; target_alt is repetition 2 or absent.
    assert torch.allclose(_as_complex(s["target"]).abs(), reps[1].abs(), atol=1e-5)
    if n == 3:
        assert bool(s[TARGET_ALT_PRESENT_KEY])
        assert torch.allclose(_as_complex(s[TARGET_ALT_KEY]).abs(), reps[2].abs(), atol=1e-5)
    else:
        assert not bool(s[TARGET_ALT_PRESENT_KEY])
        assert not s[TARGET_ALT_KEY].data.any()


@pytest.mark.parametrize(
    ("kw", "fragment"),
    [
        ({"use_repetitions": False}, "input_repetition='random' is not honoured"),
        ({"single_contrast": False}, "input_repetition='random' is not honoured"),
        (
            {"target_mode": "r2r", "n2n_pairing": "ordered"},
            "input_repetition='random' is not honoured",
        ),
        ({"n2n_pairing": "random_pair"}, "n2n_pairing"),
    ],
)
def test_the_refused_neighbours_still_raise(three_groups, kw: _Neighbour, fragment) -> None:
    kwargs: _Neighbour = {"single_contrast": True, "target_mode": "same_repetition", **kw}
    with pytest.raises(ValueError, match=fragment):
        M4RawRepetitionDataset(
            h5_files=three_groups[0],
            coil_processing_mode="none",
            input_repetition="random",
            nex_target_exclude_input=True,
            pair_seed=1,
            **kwargs,
        )
