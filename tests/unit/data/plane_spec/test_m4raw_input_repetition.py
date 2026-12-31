"""``input_repetition``: which acquired M4Raw repetition a training sample serves.

Synthetic three-repetition groups on disk, CPU only, no model. Each repetition has its
own noise and its own global receiver phase, so the served input names the repetition
it came from exactly, and a target left in repetition 0's frame is ~105 deg off.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch

from spectramr.data.index.m4raw_identity import parse_m4raw_file_id
from spectramr.data.nex_averaging import reduce_reps as _average_reps
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.data.plane_spec.m4raw_input_repetition import (
    VALID_INPUT_REPETITIONS,
    InputRepetitionDraw,
    validate_input_repetition,
)
from tests.utils import h5_fixture as h5fx

_PHASES = (0.3, 2.2, -1.5)


def _write_group(tmp_path):
    rng = np.random.default_rng(11)
    shape = (1, 2, 16, 16)
    base = np.zeros(shape, dtype=np.complex64)
    base[..., 4:12, 4:12] = 1.0
    files, reps = [], []
    for i, phase in enumerate(_PHASES, start=1):
        noisy = base + 0.05 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        img = (noisy * np.exp(1j * phase)).astype(np.complex64)
        k = np.fft.fftshift(
            np.fft.fft2(np.fft.ifftshift(img, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
        ).astype(np.complex64)
        path = tmp_path / f"2022_T1{i:02d}.h5"
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=k)
        files.append(path)
        reps.append(torch.from_numpy(k))
    return files, reps


def _dataset(files, **kw):
    kw.setdefault("target_mode", "phase_aligned_mean")
    return M4RawRepetitionDataset(
        h5_files=files, single_contrast=True, coil_processing_mode="none", **kw
    )


def _complex(image) -> torch.Tensor:
    """(2C, H, W, S) interleaved real/imag -> (S, C, H, W) complex."""
    t = image.data.permute(3, 0, 1, 2)
    return torch.complex(t[:, 0::2], t[:, 1::2])


def _served(subject, reps) -> int:
    inp = _complex(subject["input"])
    matches = [j for j, r in enumerate(reps) if torch.equal(inp, r)]
    assert len(matches) == 1, "the input must be exactly one acquired repetition"
    return matches[0]


def _draws(ds, reps, n: int = 24) -> list[int]:
    return [_served(ds[0], reps) for _ in range(n)]


def test_the_advertised_set() -> None:
    assert frozenset({"first", "random"}) == VALID_INPUT_REPETITIONS


def test_first_reproduces_the_legacy_input_and_target(tmp_path) -> None:
    """(a) The default is byte-identical to the loader before the knob existed."""
    files, reps = _write_group(tmp_path)
    legacy = _dataset(files)[0]
    first = _dataset(files, input_repetition="first")[0]
    for key in ("input", "target", "kspace"):
        assert torch.equal(first[key].data, legacy[key].data)
    assert torch.equal(_complex(first["input"]), reps[0])
    torch.testing.assert_close(
        _complex(first["target"]), _average_reps(reps, "phase_aligned_mean"), rtol=0, atol=0
    )
    assert first["repetition_index"] == parse_m4raw_file_id(files[0].stem).repetition


def test_first_never_draws(tmp_path) -> None:
    """(c) The validation split's setting serves repetition 0 on every call."""
    files, reps = _write_group(tmp_path)
    ds = _dataset(files, input_repetition="first")
    torch.manual_seed(0)
    assert set(_draws(ds, reps)) == {0}


def test_unknown_value_raises_at_construction(tmp_path) -> None:
    """(d)"""
    files, _ = _write_group(tmp_path)
    with pytest.raises(ValueError, match="Unknown input_repetition"):
        _dataset(files, input_repetition="last")


@pytest.mark.parametrize(
    ("kw", "fragment"),
    [
        ({"target_mode": "rep_pair", "nex_target_exclude_input": True,
          "n2n_pairing": "random_pair"}, "n2n_pairing"),
        ({"target_mode": "complex_mean"}, "target_mode='complex_mean'"),
        ({"use_repetitions": False}, "use_repetitions=False"),
        ({"nex_target_exclude_input": True}, "leave-one-out"),
    ],
)
def test_random_raises_where_it_would_go_unread(tmp_path, kw, fragment) -> None:
    files, _ = _write_group(tmp_path)
    with pytest.raises(ValueError, match=fragment):
        _dataset(files, input_repetition="random", **kw)


def test_validator_refuses_the_cross_contrast_route_and_coil_maps() -> None:
    common = {
        "target_mode": "phase_aligned_mean",
        "use_repetitions": True,
        "nex_target_exclude_input": False,
    }
    with pytest.raises(ValueError, match="cross-contrast"):
        validate_input_repetition("random", single_contrast=False, has_coil_maps=False, **common)
    with pytest.raises(ValueError, match="coil maps"):
        validate_input_repetition("random", single_contrast=True, has_coil_maps=True, **common)
    ok = validate_input_repetition("random", single_contrast=True, has_coil_maps=False, **common)
    assert ok == "random"


def test_random_under_rep_pair_is_honoured_with_leave_one_out() -> None:
    """P16: rep_pair + random draws an ordered pair (m4raw_pair_draw) and is legal."""
    ok = validate_input_repetition(
        "random",
        target_mode="rep_pair",
        use_repetitions=True,
        single_contrast=True,
        nex_target_exclude_input=True,
        has_coil_maps=False,
    )
    assert ok == "random"


def test_a_pickled_draw_reseeds_in_the_receiving_process() -> None:
    """A worker never inherits the parent's stream position."""
    draw = InputRepetitionDraw("random")
    torch.manual_seed(1)
    draw(3)
    clone = pickle.loads(pickle.dumps(draw))
    assert clone.mode == "random" and clone._rng is None
    assert draw(1) == 0  # one loaded repetition: nothing to choose
    with pytest.raises(ValueError, match="no repetitions"):
        draw(0)
