"""``M4RawRepetitionDataset``: what the split targets serve, and the alternate input.

The split itself is the strategy's (``test_repetition_split.py``); these pin the dataset's half
of the contract -- what reaches the subject under a split target, and what is refused at
construction rather than at iteration 1.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import spectramr.data.plane.datasets.m4raw as m4raw_mod
from spectramr.data.m4raw.constants import REPETITION_STACK_KEY
from spectramr.data.nex_averaging import reduce_reps as _average_reps
from spectramr.data.m4raw.reads import _load_reps_or_skip
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.data.plane_spec.m4raw_modes import publishes_noise_covariance
from tests.utils import h5_fixture as h5fx
from tests.utils.nex_oracle import phase_align

_SHAPE = (2, 4, 32, 32)  # (S, C, H, W): 4 coils, like M4Raw
_UNSAMPLED = 6


def _write(path, *, seed: int, unsampled_cols: int = 0) -> None:
    """Smooth 4-coil anatomy plus noise, so ESPIRiT has something to calibrate."""
    rng = np.random.default_rng(seed)
    _, _, h, w = _SHAPE
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)]
    sens = np.stack([np.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres])
    anatomy = ((xx**2 + yy**2) < 0.5) * 20.0
    image = sens[None] * anatomy + rng.normal(size=_SHAPE) + 1j * rng.normal(size=_SHAPE)
    kspace = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image, axes=(-2, -1))), axes=(-2, -1))
    kspace = (kspace / np.sqrt(h * w)).astype(np.complex64)
    if unsampled_cols:
        kspace[..., -unsampled_cols:] = 0
    with h5fx.File(str(path), "w") as f:
        f.create_dataset("kspace", data=kspace)


def _dataset(tmp_path, *, reps=("01",), unsampled_cols=0, **kw) -> M4RawRepetitionDataset:
    files = []
    for i, rep in enumerate(reps):
        path = tmp_path / f"2022_T1{rep}.h5"
        _write(path, seed=i, unsampled_cols=unsampled_cols)
        files.append(path)
    kw.setdefault("coil_processing_mode", "none")
    return M4RawRepetitionDataset(h5_files=files, single_contrast=True, use_repetitions=True, **kw)


def _complex(stacked: torch.Tensor) -> torch.Tensor:
    """``(2C, H, W, S)`` interleaved -> ``(S, C, H, W)`` complex."""
    return torch.complex(stacked[0::2], stacked[1::2]).permute(3, 0, 1, 2)


def _stacked(kspace: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`_complex`: ``(S, C, H, W)`` complex -> ``(2C, H, W, S)``."""
    out = torch.empty(2 * kspace.shape[1], *kspace.shape[2:], kspace.shape[0])
    out[0::2] = kspace.real.permute(1, 2, 3, 0)
    out[1::2] = kspace.imag.permute(1, 2, 3, 0)
    return out


class TestSplitTargetsServeTheMeasurement:
    """Under ``r2r``/``nullspace_r2r`` the loader serves the measured repetition unsplit, as a
    one-slot stack; ``NoiseToNoiseStrategy`` splits it (``test_repetition_split.py``, M8f)."""

    @staticmethod
    def _repetition(ds: M4RawRepetitionDataset) -> torch.Tensor:
        paths = [m4raw_mod.Path(p) for p in ds.index[0]["paths"]]
        return _load_reps_or_skip(paths, "measured reference", None)[0]

    def test_the_stack_is_the_measured_repetition_alone(self, tmp_path) -> None:
        ds = _dataset(tmp_path, target_mode="r2r", n2n_pairing="ordered", unsampled_cols=_UNSAMPLED)
        served = ds[0]
        stack = served[REPETITION_STACK_KEY].data
        assert stack.shape == served["input"].data.shape == (8, 32, 32, 2)
        torch.testing.assert_close(stack, served["input"].data)
        torch.testing.assert_close(_complex(stack), self._repetition(ds), atol=1e-5, rtol=1e-5)
        assert "target" not in served and "input_measured" not in served


    def test_leave_one_out_does_not_gate_it(self, tmp_path) -> None:
        """Shared with the val split; the training split never averages."""
        ds = _dataset(
            tmp_path, target_mode="r2r", n2n_pairing="ordered", nex_target_exclude_input=True
        )
        assert len(ds) == 1

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"target_mode": "r2r"}, "n2n_pairing 'ordered'"),
            ({"target_mode": "nullspace_r2r"}, "n2n_pairing 'ordered'"),
            ({"target_mode": "nullspace_r2r", "n2n_pairing": "ordered"}, "coil_maps_root"),
            (
                {"target_mode": "nullspace_r2r", "n2n_pairing": "ordered", "r2r_whitening": "x"},
                "Unknown r2r_whitening",
            ),
            (
                {
                    "target_mode": "nullspace_r2r",
                    "n2n_pairing": "ordered",
                    "coil_processing_mode": "rss",
                },
                "PHYSICAL coil vector",
            ),
        ],
    )
    def test_an_unusable_declaration_raises_at_construction(self, tmp_path, kwargs, message):
        with pytest.raises(ValueError, match=message):
            _dataset(tmp_path, **kwargs)

    @pytest.mark.parametrize(
        ("mode", "source", "whitening", "published"),
        [
            ("r2r", "committed", "committed", False),
            ("r2r", "self_calibrated", "committed", True),
            ("nullspace_r2r", "committed", "committed", False),
            ("nullspace_r2r", "committed", "self_calibrated", True),
        ],
    )
    def test_a_self_calibrated_split_publishes_the_scans_covariance(
        self, mode, source, whitening, published
    ) -> None:
        """The strategy reads ``noise_covariance`` off the training batch to split with it."""
        assert publishes_noise_covariance(False, mode, source, whitening) is published

    def test_average_reps_refuses_it(self) -> None:
        with pytest.raises(ValueError, match="is not an average"):
            _average_reps(
                [torch.zeros(1, 4, 4, 4, dtype=torch.complex64)], "nullspace_r2r"
            )

class TestAlternateInput:
    _REPS = ("01", "02", "03")

    def _loo(self, tmp_path, **kw) -> M4RawRepetitionDataset:
        return _dataset(
            tmp_path,
            reps=self._REPS,
            target_mode="phase_aligned_mean",
            nex_target_exclude_input=True,
            emit_alternate_input=True,
            **kw,
        )

    def test_it_is_repetition_one_in_the_inputs_phase_frame(self, tmp_path) -> None:
        ds = self._loo(tmp_path)
        subject = ds[0]
        paths = [m4raw_mod.Path(p) for p in ds.index[0]["paths"]]
        reps = _load_reps_or_skip(paths, "alt reference", None)
        expected = phase_align(reps[1], reps[0])
        assert torch.allclose(_complex(subject["input_alt"].data), expected, atol=1e-4)
        assert subject["input_alt"].data.shape == subject["input"].data.shape

    def test_it_is_aligned_not_raw(self, tmp_path) -> None:
        """A repetition with a receiver phase offset must arrive rotated back."""
        ds = self._loo(tmp_path)
        subject = ds[0]
        inp, alt = _complex(subject["input"].data), _complex(subject["input_alt"].data)
        dot = (alt * inp.conj()).sum(dim=(-2, -1))
        assert float(dot.angle().abs().max()) < 1e-4

    def test_off_by_default(self, tmp_path) -> None:
        ds = _dataset(tmp_path, reps=self._REPS, target_mode="phase_aligned_mean")
        assert "input_alt" not in ds[0]

    @pytest.mark.parametrize("mode", ["r2r", "nullspace_r2r"])
    @pytest.mark.parametrize(
        "knob", ["emit_alternate_input", "emit_heldout_repetitions", "emit_target_alt"]
    )
    def test_a_split_target_refuses_every_extra_repetition_by_name(self, tmp_path, mode, knob):
        """PLANTED: the split serves one repetition, so each would align it onto itself."""
        with pytest.raises(ValueError, match=knob):
            _dataset(
                tmp_path,
                reps=self._REPS,
                target_mode=mode,
                n2n_pairing="ordered",
                coil_maps_root=tmp_path,
                **{knob: True},
            )

    def test_refused_without_repetitions(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="use_repetitions=False"):
            M4RawRepetitionDataset(h5_files=[], use_repetitions=False, emit_alternate_input=True)

    def test_refused_on_a_group_with_one_repetition(self, tmp_path) -> None:
        with pytest.raises(ValueError, match=">= 2 repetitions"):
            _dataset(
                tmp_path,
                reps=("01",),
                target_mode="phase_aligned_mean",
                emit_alternate_input=True,
            )
