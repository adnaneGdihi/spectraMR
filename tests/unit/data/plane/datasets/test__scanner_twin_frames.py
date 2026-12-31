"""The lines and the receiver of an item of several frames. SIMULATED."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("spectramr_io.scanner_closed", reason="needs a spectramr_io with the twin")

from spectramr.config.schemas.data.scanner_twin_digitiser import DigitiserSchema
from spectramr.data.plane.datasets._scanner_twin_frames import frame_mask, frame_plays, received
from spectramr.data.plane.datasets._scanner_twin_receiver import converter

N, FRAMES = 32, 3


def _plays(own):
    preset = SimpleNamespace(line_pattern="random", acceleration=3.0, center_fraction=0.1)
    config = SimpleNamespace(matrix=N, scanners={"a": preset})
    _, [(protocol, seed, lines)] = frame_plays(config, "p", "a", 5, frames=FRAMES, own=own)
    assert protocol == "p"
    return seed, lines


def test_frames_share_their_lines_unless_a_stream_draws_them():
    seed, lines = _plays(None)
    same = frame_mask(lines, FRAMES, N, torch.device("cpu"))
    assert same.shape == (FRAMES, N, N)
    assert same.sum() == len(lines) * N
    assert torch.equal(same[0], same[1])
    other_seed, others = _plays("x.lines")
    drawn = frame_mask(others, FRAMES, N, torch.device("cpu"))
    assert seed == other_seed
    assert not torch.equal(drawn[0], drawn[1])
    assert others != _plays("y.lines")[1]


def test_the_receiver_adds_its_noise_and_rounds_after_it():
    signal = torch.zeros(2, 4096, dtype=torch.complex64)
    noisy = received(signal, 0.5, 7, None)
    assert float(noisy.real.std()) == pytest.approx(0.5, rel=0.05)
    assert torch.equal(noisy, received(signal, 0.5, 7, None))
    assert len(noisy.real.unique()) > 2**4
    row = DigitiserSchema(bits=4, fill=0.9, oversampling=1)
    coarse = received(signal, 0.5, 7, converter(row))
    assert len(coarse.real.unique()) <= 2**4
