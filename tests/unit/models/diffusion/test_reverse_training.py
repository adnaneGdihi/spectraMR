"""The training forward runs the sampler's per-call operators: same output, a gradient, no refusal.

No generator is built: a stub carries the attributes the training entry reads and borrows the
generator's own sampler-kwargs methods, so the host it builds is the one ``sample()`` builds.
"""

from __future__ import annotations

import copy
import gc
from pathlib import Path

import pytest
import torch
import yaml

from spectramr.models.diffusion import kspace_process
from spectramr.models.diffusion.reverse_hooks import call_operators, prepare_reverse
from spectramr.models.diffusion.reverse_operators import (
    engaged_operators,
    refuse_inference_only_for_selection,
    trained_operators,
    training_overrides,
)
from spectramr.models.diffusion.reverse_physics import (
    resolve_reverse_physics,
    resolve_reverse_physics_kwargs,
)
from spectramr.models.diffusion.reverse_training import (
    _EPS,
    _HOST_CHECKS_OFF,
    operators_in_training,
    train_through_call_operators,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import (
    KSpaceColdDiffusionGenerator as Gen,
)
from tests.unit.models.diffusion import _reverse_phantom as P

pytestmark = pytest.mark.unit

MODE = "replace_freeze_dc_t0"
#: operator -> (dc_method, reverse physics knobs) of the arm that declares it.
OPERATORS = {
    "decay_envelope": ("hard", {"decay_envelope": "per_sample"}),
    "fitted_trust": (
        "noise_adaptive",
        {"decay_envelope": "per_sample", "dc_trust": "fitted_decay"},
    ),
    "joint_tv": ("hard", {"projection": "joint_tv"}),
    "spirit": ("hard", {"projection": "spirit"}),
}
ARMS = (
    Path(__file__).resolve().parents[4] / "experiments/inprogress/kspace_filling/ablations/reverse"
)
TRAINED_ARMS = ["decay_envelope", "additive_normalized_decay", "fitted_trust", "joint_tv", "spirit"]


class Stub(P.Oracle):
    """The generator attributes the training entry and ``_sampler_kwargs`` read."""

    _sampler_kwargs = Gen._sampler_kwargs
    _dc_noise_kwargs = Gen._dc_noise_kwargs

    def __init__(self, estimate, proc, dc_method, physics, *, sigma=0.0, train_ops=True):
        super().__init__(estimate, proc)
        self.num_timesteps, self._sampling_steps = P.T, P.T
        self._dc_method, self._dc_weight, self._reverse_mode = dc_method, 1.0, MODE
        self._reverse_physics, self._sampler_name = physics, "cold_mri"
        self._reverse_clip_ratio = self._output_kspace_clip_ratio = 1.3
        self._clip_reference, self._kspace_log_scaled = "band_local", False
        self._sampler_sigma, self._sampler_seed, self._selection_rule = sigma, 0, "fixed"
        self._refine_alpha = self._freeze_from_acceleration = self._dc_passthrough_size = None
        self._integrity_check, self.dc_noise_sigma_source = "raise", "estimate"
        self._train_reverse_operators = train_ops
        self.last_clip_stats = None


def _setting(name, **kw):
    dc, knobs = OPERATORS[name]
    proc = P.process(8.0)
    target = P.kspace()
    mask = P.mask(proc)
    gen = torch.Generator().manual_seed(3)
    estimate = target * (1.0 + 0.5 * torch.randn(target.shape, generator=gen))
    physics = resolve_reverse_physics(MODE, dc, **knobs)
    return Stub(estimate, proc, dc, physics, **kw), target * mask, mask


def _first_sampler_call(stub, meas, mask, monkeypatch, lines=None) -> torch.Tensor:
    calls = []

    def recording(*args, **kwargs):
        calls.append(real(*args, **kwargs))
        return calls[-1]

    from spectramr.models.diffusion.kspace_process import reverse_replace_freeze_dc

    real = reverse_replace_freeze_dc.call_operators
    monkeypatch.setattr(reverse_replace_freeze_dc, "call_operators", recording)
    from spectramr.models.diffusion.samplers import get_sampler

    kwargs = stub._sampler_kwargs("cold_mri", P.T, None, meas.shape[0])
    sampler = get_sampler("cold_mri", **kwargs)
    sampler.sample(meas, mask, start_timestep=P.HEAD, measured_lines=lines)
    assert calls, "the patched call_operators was never reached"
    return calls[0]


@pytest.mark.parametrize("name", sorted(OPERATORS))
def test_training_equals_the_samplers_first_call(name, monkeypatch) -> None:
    stub, meas, mask = _setting(name)
    expected = _first_sampler_call(stub, meas, mask, monkeypatch)
    got = train_through_call_operators(
        stub, stub.target.clone(), {"kspace_measured": meas, "mask": mask}
    )
    assert torch.allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", sorted(OPERATORS))
def test_the_gradient_reaches_the_unmeasured_bins(name) -> None:
    stub, meas, mask = _setting(name)
    estimate = stub.target.clone().requires_grad_(True)
    out = train_through_call_operators(stub, estimate, {"kspace_measured": meas, "mask": mask})
    free = 1.0 - mask
    (out * free).pow(2).sum().backward()
    grad = estimate.grad
    assert bool(torch.isfinite(grad).all())
    assert float((grad * free).abs().sum()) > 0


def test_the_training_entry_engages_only_when_the_cohort_trains_operators() -> None:
    stub, _, _ = _setting("spirit")
    assert operators_in_training(stub) == {"projection"}
    stub._train_reverse_operators = False
    assert operators_in_training(stub) == frozenset()


def test_a_clip_ratio_other_than_the_samplers_is_refused() -> None:
    stub, meas, mask = _setting("decay_envelope")
    stub._output_kspace_clip_ratio = 2.0
    with pytest.raises(ValueError, match="reverse_clip_ratio"):
        train_through_call_operators(stub, meas, {"kspace_measured": meas, "mask": mask})


def _arm_facts(stem: str) -> tuple[frozenset[str], dict]:
    raw = yaml.safe_load((ARMS / f"experiment_11_reverse_{stem}.yaml").read_text())
    model_kwargs = raw["model"]["model_kwargs"]
    dc = raw["physics"]["data_consistency"]["method"]
    physics = resolve_reverse_physics_kwargs(
        model_kwargs["reverse_sampling_mode"], dc, model_kwargs
    )
    return engaged_operators(physics, dc, model_kwargs.get("sampler_sigma", 0.0)), raw


@pytest.mark.parametrize("stem", TRAINED_ARMS)
def test_the_refusal_is_silent_for_the_arms_that_train_their_operators(stem) -> None:
    from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort

    engaged, raw = _arm_facts(stem)
    assert engaged - {"data_consistency"}, "the arm declares a per-call operator"
    refuse_inference_only_for_selection(engaged, trained_operators(is_kspace_filling_cohort(raw)))


def test_the_refusal_still_fires_for_an_operator_training_never_runs() -> None:
    engaged, _ = _arm_facts("decay_envelope")
    with pytest.raises(ValueError, match="step_noise"):
        refuse_inference_only_for_selection(engaged | {"step_noise"}, trained_operators(True))
    with pytest.raises(ValueError, match="decay_envelope"):
        refuse_inference_only_for_selection(engaged, trained_operators(False))


def _fresh_host_call(stub, x, meas, mask):
    """The per-step construction the cached host replaces: a new host for every call."""
    from spectramr.models.diffusion.samplers import get_sampler

    kw = stub._sampler_kwargs("cold_mri", stub._sampling_steps, None, x.shape[0])
    kw.update(training_overrides())
    kw.update(_HOST_CHECKS_OFF)
    host = get_sampler("cold_mri", **kw).diffusion
    obs = host._observed_support(meas, mask, _EPS)
    ctx = prepare_reverse(host, meas, obs, eps=_EPS, in_training=True)
    out = call_operators(host, x, meas, obs, ctx, _EPS, step=0, where="training forward")
    return out, host.last_call_clip_stats


def _cached_host(stub):
    return stub.__dict__["_reverse_training_host"].host


@pytest.mark.parametrize("name", sorted(OPERATORS))
def test_the_cached_host_matches_a_fresh_host_on_every_call(name) -> None:
    stub, meas, mask = _setting(name)
    g = torch.Generator().manual_seed(11)
    for scale in (0.5, 0.25, 0.7):
        x = stub.target * (1.0 + scale * torch.randn(stub.target.shape, generator=g))
        got = train_through_call_operators(stub, x.clone(), {"kspace_measured": meas, "mask": mask})
        want, want_stats = _fresh_host_call(stub, x.clone(), meas, mask)
        assert torch.allclose(got, want, rtol=1e-5, atol=1e-6)
        for a, b in zip(stub.last_clip_stats, want_stats, strict=True):
            assert torch.allclose(a, b)


def test_the_host_is_built_once_and_stays_out_of_the_module_tree() -> None:
    stub, meas, mask = _setting("joint_tv")
    keys, params = list(stub.state_dict()), list(stub.parameters())
    kw = {"kspace_measured": meas, "mask": mask}
    train_through_call_operators(stub, stub.target.clone(), kw)
    first = _cached_host(stub)
    train_through_call_operators(stub, stub.target.clone(), kw)
    assert _cached_host(stub) is first
    assert list(stub.state_dict()) == keys
    assert [id(p) for p in stub.parameters()] == [id(p) for p in params]
    assert "_reverse_training_host" not in stub._modules
    assert not any(m is first for m in stub.modules())


def test_a_changed_fixed_kwarg_builds_a_fresh_host() -> None:
    stub, meas, mask = _setting("decay_envelope")
    kw = {"kspace_measured": meas, "mask": mask}
    train_through_call_operators(stub, stub.target.clone(), kw)
    first = _cached_host(stub)
    stub._reverse_clip_ratio = stub._output_kspace_clip_ratio = 2.0
    train_through_call_operators(stub, stub.target.clone(), kw)
    assert _cached_host(stub) is not first
    assert _cached_host(stub).reverse_clip_ratio == 2.0


def test_a_copied_generator_builds_a_host_bound_to_itself() -> None:
    stub, meas, mask = _setting("spirit")
    kw = {"kspace_measured": meas, "mask": mask}
    train_through_call_operators(stub, stub.target.clone(), kw)
    twin = copy.deepcopy(stub)
    assert twin.__dict__["_reverse_training_host"].host is None
    train_through_call_operators(twin, twin.target.clone(), kw)
    assert _cached_host(twin) is not _cached_host(stub)
    assert _cached_host(twin).model is twin
    assert _cached_host(stub).model is stub


def test_a_data_parallel_replica_gets_its_own_cache_and_host() -> None:
    stub, meas, mask = _setting("joint_tv")
    kw = {"kspace_measured": meas, "mask": mask}
    train_through_call_operators(stub, stub.target.clone(), kw)
    cache, host = stub.__dict__["_reverse_training_host"], _cached_host(stub)
    replica = stub._replicate_for_data_parallel()
    assert replica.__dict__["_reverse_training_host"] is cache  # the shallow copy shares it
    train_through_call_operators(replica, replica.target.clone(), kw)
    own = replica.__dict__["_reverse_training_host"]
    assert own is not cache and own.host is not host and own.host.model is replica
    assert stub.__dict__["_reverse_training_host"] is cache
    assert cache.host is host and host.model is stub
    train_through_call_operators(stub, stub.target.clone(), kw)
    assert _cached_host(stub) is host


def test_a_cache_does_not_hold_its_generator_strongly() -> None:
    stub, meas, mask = _setting("joint_tv")
    train_through_call_operators(stub, stub.target.clone(), {"kspace_measured": meas, "mask": mask})
    cache = stub.__dict__["_reverse_training_host"]
    assert cache.owner() is stub
    del stub, meas, mask
    cache.host = None
    gc.collect()
    assert cache.owner() is None


def test_the_measurement_noise_does_not_outlive_its_call(monkeypatch) -> None:
    stub, meas, mask = _setting("decay_envelope")
    kw = {"kspace_measured": meas, "mask": mask}
    sigma = torch.full((meas.shape[0],), 0.01)
    real = stub._sampler_kwargs
    with_noise = [True]

    def kwargs_with_noise(*args):
        out = real(*args)
        if with_noise[0]:
            out["measurement_noise_sigma"] = sigma
        return out

    monkeypatch.setattr(stub, "_sampler_kwargs", kwargs_with_noise)
    train_through_call_operators(stub, stub.target.clone(), kw)
    host = _cached_host(stub)
    assert host._measurement_noise_sigma is sigma
    with_noise[0] = False
    train_through_call_operators(stub, stub.target.clone(), kw)
    assert _cached_host(stub) is host
    assert host._measurement_noise_sigma is None


def test_a_running_clip_statistic_does_not_leak_into_the_next_call() -> None:
    stub, meas, mask = _setting("decay_envelope")
    kw = {"kspace_measured": meas, "mask": mask}
    train_through_call_operators(stub, stub.target.clone(), kw)
    _cached_host(stub).last_clip_bind_fraction = torch.tensor(7.0)
    train_through_call_operators(stub, stub.target.clone(), kw)
    assert float(_cached_host(stub).last_clip_bind_fraction) <= 1.0


def test_the_sampler_runs_on_a_real_generator_that_trains_its_operators() -> None:
    """``sample()`` calls the generator for a raw estimate: with ``generator_dc`` left on, the
    forward ran the train-side call operators, which need a measurement the step never passes."""
    import torch

    from spectramr.models.diffusion.reverse_training import operators_in_training
    from spectramr.models.generators.kspace_cold_diffusion_generator import (
        KSpaceColdDiffusionGenerator,
    )

    torch.manual_seed(0)
    model = KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        attention_type="none",
        process_type="cold_diffusion",
        kspace_log_scaled=False,
        condition_with_smaps=False,
        reverse_sampling_mode="replace_freeze_dc",
        reverse_decay_envelope="per_sample",
        train_reverse_operators=True,
    ).eval()
    assert operators_in_training(model) == frozenset({"decay_envelope"})
    mask = torch.ones(1, 1, 32, 32)
    mask[..., ::2] = 0
    measurement = torch.randn(1, 2, 32, 32) * mask
    with torch.no_grad():
        out = model.sample(measurement=measurement, mask=mask, inference_timesteps=3)
    assert out.shape == measurement.shape
    assert torch.isfinite(out).all()


def test_training_drops_never_acquired_lines_as_the_sampler_does() -> None:
    """The training twin of ``denoise``: junk on lines the scanner never wrote changes nothing."""
    stub, meas, mask = _setting("spirit")
    acquired = torch.ones(2, 1, P.H, P.W)
    acquired[:, :, :8] = 0.0
    kwargs = {"kspace_measured": meas * acquired, "mask": mask * acquired, "acquired": acquired}
    clean = train_through_call_operators(stub, stub.target * acquired, dict(kwargs))
    junk = stub.target + 50.0 * stub.target.abs().amax() * (1.0 - acquired)
    assert torch.equal(train_through_call_operators(stub, junk, dict(kwargs)), clean)


def test_a_generator_without_geometry_planes_still_gets_the_plane_for_its_operators() -> None:
    """Planted: the strategy used to hand ``acquired`` to geometry-plane backbones only."""
    from types import SimpleNamespace

    from spectramr.models.diffusion.reverse_training import training_reads_acquired

    stub, _, _ = _setting("decay_envelope")
    assert training_reads_acquired(SimpleNamespace(module=stub))
    stub._train_reverse_operators = False
    assert not training_reads_acquired(stub)
    stub.kspace_geometry_channels = 6
    assert training_reads_acquired(stub)
    assert not training_reads_acquired(object())


@pytest.mark.parametrize("name", sorted(OPERATORS))
def test_training_equals_the_samplers_first_call_under_partial_fov(name, monkeypatch) -> None:
    stub, meas, mask = _setting(name)
    lines = torch.ones(2, P.H, dtype=torch.bool)
    lines[:, :6] = False
    plane = lines[:, None, :, None].float()
    meas, mask = meas * plane, mask * plane
    expected = _first_sampler_call(stub, meas, mask, monkeypatch, lines)
    got = train_through_call_operators(
        stub, stub.target.clone(), {"kspace_measured": meas, "mask": mask, "acquired": plane}
    )
    assert torch.allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("projection", ["spirit", "joint_tv"])
def test_a_loud_log_scaled_estimate_does_not_swamp_the_projection(projection) -> None:
    """An untrained network's log-scaled output peaks near 28, which is 1e12 in linear k-space."""
    from spectramr.data.normalization.kspace_log import compress_kspace_log

    linear = P.kspace()
    target = compress_kspace_log(50 * linear / linear.abs().amax(), channel_dim=1)
    proc = P.process(8.0)
    level = torch.full((2,), P.HEAD)
    mask = proc.cascade_batch_masks(level, (P.H, P.W), torch.device("cpu")).float()
    measured = target * mask

    def gradient_norm(name: str) -> torch.Tensor:
        """Median over five draws of the loss gradient that reaches the raw estimate."""
        host = P.sampler(
            P.Oracle(target, proc),
            "replace_freeze_dc_t0",
            projection=name,
            clip_reference="band_local",
            reverse_clip_ratio=1.3,
            kspace_log_scaled=True,
            integrity_check="off",
        )
        ctx = prepare_reverse(host, measured, mask, eps=_EPS, in_training=True)
        norms = []
        for seed in range(5):
            noise = torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
            raw = (12.0 * noise).requires_grad_()
            out = call_operators(host, raw, measured, mask, ctx, _EPS, step=0, where="test")
            if name != "none":
                assert host.last_call_clip_stats is not None
                assert host.last_call_clip_stats[0] < 0.1
            ((out - target).abs() * (1 - mask)).sum().backward()
            assert raw.grad is not None
            norms.append(raw.grad.norm())
        return torch.stack(norms).median()

    # Measured 1.3x (spirit) and 1.4x (joint_tv); an unclamped estimate gives 4.5x and 2.8x,
    # and one through the TV iterations and their weight 5.8x.
    assert gradient_norm(projection) < 2.3 * gradient_norm("none")
