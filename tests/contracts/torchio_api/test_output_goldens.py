"""Every implementation reproduces the outputs frozen from torchio (the oracle after torchio leaves).

Each test id names its equivalence level and its case:

- ``frozen:<case>``: the output matches the frozen fingerprint (tolerance as in ``mismatch``).
- ``twin-frozen:<case>``: torchio's frozen draws (``torchio_frozen_parameters.json``) injected
  into the deterministic twin reproduce the frozen fingerprint.
- ``twin-moments:transform:RandomNoise``: the noise field is itself a draw, so with the frozen
  mean and std injected only the residual's moments can match.
- ``draw-admissible:<case>``: the implementation's own draw is one torchio could have made
  (parameters in range, patches inside the volume and centred on positive weight), and its
  output is its twin replayed with that draw.

An implementation drawing from torch's generator is held at ``frozen`` on every case, as before
the split. One drawing from its own streams (it exports ``draw_scope``) cannot reproduce torch's
stream: its deterministic cases stay at ``frozen``, and its random cases are held by the other
three levels instead. Each skip names the level that holds the case.
"""

import json
from pathlib import Path

import pytest
import torch

from tests.contracts.torchio_api import _parameters
from tests.contracts.torchio_api._output_cases import (
    CASES,
    SAMPLERS,
    _subject,
    fingerprint,
    mismatch,
)

GOLDENS = json.loads(Path(__file__).with_name("torchio_output_goldens.json").read_text())["cases"]
FROZEN = _parameters.load()
NOISE = "transform:RandomNoise"
TWINS = [n for n in FROZEN if n != NOISE]
TORCH_STREAM = "draws from torch's generator: frozen:<case> holds this case"


def _why(tensors, name) -> list[str]:
    got = [fingerprint(t) for t in tensors]
    if len(got) != len(GOLDENS[name]):
        return [f"{len(got)} tensors, frozen {len(GOLDENS[name])}"]
    whys = (mismatch(g, w) for g, w in zip(got, GOLDENS[name], strict=True))
    return [f"[{i}]: {why}" for i, why in enumerate(whys) if why]


def test_every_case_is_frozen():
    assert set(GOLDENS) == set(CASES)
    assert (
        sum(name.split(":")[1] in SAMPLERS for name in CASES if name.startswith("sampler:")) == 36
    )
    random = {n for n in CASES if n.split(":")[1] in _parameters.ADMISSIBLE}
    assert set(FROZEN) == random | {n for n in CASES if n.split(":")[0] in ("sampler", "queue")}


@pytest.mark.parametrize("name", list(CASES), ids=[f"frozen:{n}" for n in CASES])
def test_outputs_match_the_frozen_torchio_outputs(tio, name):
    if name in FROZEN and _parameters.draws_from_streams(tio):
        pytest.skip("draws from its own streams: held by twin-* and draw-admissible:<case>")
    assert not _why(CASES[name](tio), name)


@pytest.mark.parametrize("name", TWINS, ids=[f"twin-frozen:{n}" for n in TWINS])
def test_the_twin_with_torchios_draws_matches_the_frozen_output(tio, name):
    if not _parameters.draws_from_streams(tio):
        pytest.skip(TORCH_STREAM)
    assert not _why(_parameters.twin_tensors(tio, name, FROZEN[name]), name)


@pytest.mark.parametrize("name", [NOISE], ids=[f"twin-moments:{NOISE}"])
def test_the_noise_twin_with_torchios_draws_has_the_frozen_moments(tio, name):
    if not _parameters.draws_from_streams(tio):
        pytest.skip(TORCH_STREAM)
    ((twin, arguments),) = FROZEN[name]
    out = getattr(tio.transforms, twin)(**arguments)(_subject(tio))
    residual = (out["image"].data - _subject(tio)["image"].data).double()
    mean, std = float(arguments["mean"]["image"]), float(arguments["std"]["image"])
    assert abs(residual.mean().item() - mean) < 5 * std / residual.numel() ** 0.5
    assert abs(residual.std().item() - std) < 0.05 * std
    assert torch.equal(out["label"].data, _subject(tio)["label"].data)
    kinds = [[list(t.shape), str(t.dtype)] for t in (out["image"].data, out["label"].data)]
    assert kinds == [[g["shape"], g["dtype"]] for g in GOLDENS[name]]


@pytest.mark.parametrize("name", list(FROZEN), ids=[f"draw-admissible:{n}" for n in FROZEN])
def test_the_implementations_own_draw_is_admissible(tio, name):
    if not _parameters.draws_from_streams(tio):
        pytest.skip(TORCH_STREAM)
    assert not _parameters.own_draw_problems(tio, name, CASES, FROZEN[name])
