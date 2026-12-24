"""Random operations: stream-keyed draws, twins against the torchio goldens, draw distributions.

The plane's draws come from Philox streams, not torch's generator, so a random operation cannot
reproduce a golden sample for sample. What can be checked: (a) the deterministic twin with the
parameters the oracle recorded reproduces the golden (Noise: the parameters reach the output,
since its field is also a Philox draw); (b) the plane's draws have the documented distribution;
(c) draws are a function of (seed, pass, sample, position) and nothing else.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.unit.data.plane._cases import matches_golden, oracle_history, plane, subject
from tests.unit.data.plane._frozen_twin import twin

volumes = twin(__name__, "spectramr.data.volumes")

RANDOM = {
    "RandomFlip": lambda t: t.RandomFlip(axes=(0, 1, 2), flip_probability=0.5),
    "RandomNoise": lambda t: t.RandomNoise(std=(0.01, 0.1)),
    "RandomBiasField": lambda t: t.RandomBiasField(),
    "RandomGamma": lambda t: t.RandomGamma(),
}


@pytest.mark.parametrize("name", sorted(set(RANDOM) - {"RandomNoise"}))
def test_the_twin_with_the_oracles_parameters_reproduces_the_golden(name):
    want, history = oracle_history(volumes, RANDOM[name])
    assert history, f"the oracle drew no {name}"
    s = subject(plane)
    for twin_name, arguments in history:
        s = getattr(plane.transforms, twin_name)(**arguments)(s)
    for key in ("image", "label"):
        assert torch.allclose(s[key].data, want[key].data, rtol=1e-6, atol=1e-6)
    assert matches_golden(f"transform:{name}", [s["image"].data, s["label"].data])


def _noise(mean, std, seed, shape=(1, 64, 64, 32)):
    s = plane.Subject(image=plane.ScalarImage(tensor=torch.zeros(shape)))
    return plane.Noise(mean=mean, std=std, seed=seed)(s)["image"].data.double()


def test_noise_injects_the_oracles_parameters():
    _want, history = oracle_history(volumes, RANDOM["RandomNoise"])
    ((_name, arguments),) = history
    kept = {k: v for k, v in arguments.items() if k not in ("include", "exclude", "copy")}
    base = subject(plane)
    got = plane.Noise(**kept)(subject(plane))
    for key, image in base.get_images_dict(intensity_only=True).items():
        mean, std = float(kept["mean"][key]), float(kept["std"][key])
        r = (got[key].data - image.data).double()
        assert abs(r.mean().item() - mean) < 5 * std / r.numel() ** 0.5 + 1e-6
        assert abs(r.std().item() - std) < 0.1 * std + 1e-6
    # std 0 leaves exactly the mean, as torchio's data + (z * 0 + mean)
    zero = {k: dict.fromkeys(v, 0) if k == "std" else v for k, v in kept.items()}
    owner = volumes.noise.Noise(**zero)(subject(volumes))
    assert torch.equal(plane.Noise(**zero)(subject(plane))["image"].data, owner["image"].data)


def test_noise_field_is_a_seeded_standard_normal():
    r = _noise(0.25, 2.0, seed=5)
    z = ((r - 0.25) / 2.0).flatten().numpy()
    assert abs(z.mean()) < 5 / len(z) ** 0.5 and abs(z.std() - 1) < 0.01
    assert abs(np.mean(np.abs(z) < 1) - 0.6827) < 0.01
    assert torch.equal(r, _noise(0.25, 2.0, seed=5))
    assert not torch.equal(r, _noise(0.25, 2.0, seed=6))


def test_a_random_operation_outside_a_draw_scope_raises():
    with pytest.raises(RuntimeError, match="draw_scope"):
        plane.RandomGamma()(subject(plane))
    with pytest.raises(RuntimeError, match="draw_scope"):
        plane.Flip(0, p=0.5)(subject(plane))


def test_a_scope_without_seed_needs_an_installed_plan(monkeypatch):
    from spectramr.core import seeding

    monkeypatch.setattr(seeding, "_ACTIVE_PLAN", None, raising=False)
    monkeypatch.setattr("spectramr.data.plane.draws.active_plan", lambda: None)
    with plane.draw_scope("a"), pytest.raises(RuntimeError, match="SeedPlan"):
        plane.RandomGamma()(subject(plane))


def _run(sample, pass_index=0, seed=3):
    with plane.draw_scope(sample, pass_index=pass_index, seed=seed):
        chain = plane.Compose(
            [plane.RandomFlip(axes=(0, 1, 2)), plane.RandomGamma(), plane.RandomNoise()]
        )
        return chain(subject(plane))


def test_draws_depend_on_seed_pass_and_sample_only():
    a, b = _run("s0"), _run("s0")
    assert torch.equal(a["image"].data, b["image"].data)
    assert a.applied_transforms == b.applied_transforms
    for other in (_run("s1"), _run("s0", pass_index=1), _run("s0", seed=4)):
        assert not torch.equal(a["image"].data, other["image"].data)


def test_the_draw_counter_travels_with_copies_and_pickles():
    import pickle

    with plane.draw_scope("s", seed=1):
        s = plane.RandomGamma()(subject(plane))
        n = s._plane_draws
        assert n > 0
        assert s.copy()._plane_draws == n == pickle.loads(pickle.dumps(s))._plane_draws


def _over_samples(draw, n):
    """One draw per sample: a sample's draws are fixed by its key, so a distribution spans samples."""
    s = subject(plane)
    out = []
    for i in range(n):
        s._plane_draws = 0
        with plane.draw_scope(i, seed=9):
            out.append(draw(s))
    return np.array(out)


def test_one_subject_redraws_the_same_values_in_the_same_scope():
    with plane.draw_scope("same", seed=9):
        a = plane.RandomGamma().get_params((-0.3, 0.3), subject(plane), 1)
        b = plane.RandomGamma().get_params((-0.3, 0.3), subject(plane), 1)
    assert a == b


def test_draw_distributions():
    n = 4000
    flips = _over_samples(lambda s: plane.RandomFlip.get_params(0.3, s), n // 4)
    gammas = _over_samples(lambda s: plane.RandomGamma().get_params((-0.3, 0.3), s, 1)[0], n)
    noise = _over_samples(lambda s: plane.RandomNoise().get_params((0, 0), (0.0, 0.25), s)[1], n)
    assert abs(flips.mean() - 0.3) < 0.03
    log_gamma = np.log(gammas)
    assert log_gamma.min() >= -0.3 and log_gamma.max() < 0.3
    assert abs(log_gamma.mean()) < 0.02 and abs(log_gamma.std() - 0.6 / np.sqrt(12)) < 0.01
    assert noise.min() >= 0 and noise.max() < 0.25 and abs(noise.mean() - 0.125) < 0.01


def test_history_records_the_drawn_parameters_and_replays():
    with plane.draw_scope("h", seed=2):
        out = plane.RandomBiasField()(subject(plane))
    ((name, _arguments),) = out.applied_transforms
    assert name == "BiasField"
    replay = out.get_composed_history()(subject(plane))
    assert torch.equal(replay["image"].data, out["image"].data)


def test_oracle_draws_differ_from_the_planes():
    want, _ = oracle_history(volumes, RANDOM["RandomGamma"])
    with plane.draw_scope("0", seed=11):
        got = RANDOM["RandomGamma"](plane)(subject(plane))
    assert not torch.allclose(got["image"].data, want["image"].data)
    assert volumes is not plane
