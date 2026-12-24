"""The stress harness builds each arm's DC layer as the generator does (no model build)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_ARMS = _ROOT / "experiments" / "inprogress" / "kspace_filling"


def _harness():
    spec = importlib.util.spec_from_file_location(
        "reverse_hallucination_stress",
        _ROOT / "scripts" / "diagnostics" / "reverse_hallucination_stress.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("arm", "cls_name"),
    [
        (
            "ablations/reverse/experiment_11_reverse_fitted_trust.yaml",
            "NoiseAdaptiveDataConsistency",
        ),
        ("experiment_11_kspace_cold_diffusion.yaml", "WienerGainDataConsistency"),
    ],
)
def test_the_stand_in_carries_the_arms_own_dc_layer(arm, cls_name):
    """PLANTED: the harness used one log_scaled=False noise-adaptive layer for every arm,
    so log-scaled noise_adaptive arms raised and wiener_gain arms were stressed with the
    wrong layer."""
    mod = _harness()
    path = _ARMS / arm
    proc = mod.build_process_from_config(mod.yaml.safe_load(path.read_text()))
    _method, _weight, layer = mod.arm_dc(path, proc, log=True, channels=8)
    assert type(layer).__name__ == cls_name
    assert layer.log_scaled is True


def _guard_arm(tmp_path: Path, **dc: object) -> Path:
    """The wiener_gain headline arm with its DC block swapped for the whitened guard."""
    import yaml

    doc = yaml.safe_load((_ARMS / "experiment_11_kspace_cold_diffusion.yaml").read_text())
    doc["data"]["processing"]["enable_log_scaling"] = False
    doc["physics"]["data_consistency"] = {"enabled": True, "method": "whitened_guard", **dc}
    path = tmp_path / "guard_arm.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def test_a_whitened_guard_arm_reaches_the_harness_with_its_radius_and_source(tmp_path):
    """PLANTED: arm_dc dropped guard_radius and the noise source, so every guard arm raised."""
    mod = _harness()
    path = _guard_arm(tmp_path, guard_radius=2.5, noise_sigma_source="committed")
    proc = mod.build_process_from_config(mod.yaml.safe_load(path.read_text()))
    method, _weight, layer = mod.arm_dc(path, proc, log=False, channels=8)
    assert method == "whitened_guard"
    assert type(layer).__name__ == "WhitenedGuardDataConsistency"
    assert layer.guard_radius == 2.5


def test_a_guard_arm_on_the_estimated_source_is_refused_by_the_harness(tmp_path):
    mod = _harness()
    path = _guard_arm(tmp_path, guard_radius=3.0, noise_sigma_source="estimate")
    proc = mod.build_process_from_config(mod.yaml.safe_load(path.read_text()))
    with pytest.raises(ValueError, match=r"known noise basis.*not 'estimate'"):
        mod.arm_dc(path, proc, log=False, channels=8)


def test_the_arm_noise_level_comes_from_the_one_owner(tmp_path, monkeypatch):
    """PLANTED: arm_noise_sigma called committed_noise_sigma itself, a third sigma owner."""
    import torch

    mod = _harness()
    path = _guard_arm(tmp_path, guard_radius=3.0, noise_sigma_source="committed")
    sentinel = torch.tensor([123.0])
    calls = []
    monkeypatch.setattr(
        mod, "measurement_noise_sigma", lambda *args: calls.append(args) or sentinel
    )
    assert mod.arm_noise_sigma(path, coils=4) is sentinel
    assert calls[0][0] == "committed" and calls[0][2] == 4


def test_a_whitened_guard_arm_runs_through_the_reverse_loop(tmp_path):
    """PLANTED: the sampler was built without measurement_noise_sigma, so every row of a
    guard arm raised on the first DC call."""
    import yaml

    mod = _harness()
    path = _guard_arm(tmp_path, guard_radius=3.0, noise_sigma_source="committed")
    doc = yaml.safe_load(path.read_text())
    doc["data"].setdefault("sampling", {})["patch_size"] = [64, 64]  # R=32 on 32 lines leaves no envelope bin
    path.write_text(yaml.safe_dump(doc))
    rows = mod.run_arm(path, coils=4)
    assert rows
    for row in rows:
        assert not any(key.endswith("_error") for key in row), row
        assert row["dc_method"] == "whitened_guard"
        assert row["oracle_dc_err"] < 1e-4


def _recorded_sampler_kwargs(mod, monkeypatch, path: Path) -> dict:
    """Run build_sampler on ``path`` with get_sampler recording what it was handed."""
    import yaml

    seen: dict = {}
    monkeypatch.setattr(mod, "get_sampler", lambda _name, **kw: seen.update(kw) or object())
    doc = yaml.safe_load(path.read_text())
    proc = mod.build_process_from_config(doc)
    mod.build_sampler(doc, mod.StandIn(proc, "oracle", {}, None), True, {}, "hard", 1.0)
    return seen


def test_the_harness_forwards_every_sampler_kwarg_production_forwards(monkeypatch):
    mod = _harness()
    keys = mod.production_sampler_keys()
    # Read from the generator's source, so the kwargs the harness once dropped are listed.
    assert {"reverse_dc", "observed_input", "noise_order", "selection_rule"} <= keys
    seen = _recorded_sampler_kwargs(mod, monkeypatch, _ARMS / "experiment_11_kspace_cold_diffusion.yaml")
    assert keys <= set(seen)


@pytest.mark.parametrize("dropped", ["noise_order", "reverse_dc", "observed_input", "selection_rule"])
def test_a_production_kwarg_the_harness_drops_fails(dropped):
    """PLANTED: build_sampler dropped reverse_dc / observed_input / noise_order /
    selection_rule, so arms setting them ran a different loop than validation."""
    mod = _harness()
    full = dict.fromkeys(mod.production_sampler_keys())
    mod.check_forwarded(full)
    with pytest.raises(RuntimeError, match=dropped):
        mod.check_forwarded({k: v for k, v in full.items() if k != dropped})


_SOURCE = '''
def sample(self):
    sampler_kwargs = {"model": self}
    sampler_kwargs["reverse_dc"] = 1
    {extra}
    return get_sampler("cold_mri", **sampler_kwargs)
'''


def test_the_key_reader_sees_literal_and_subscript_writes():
    mod = _harness()
    assert mod.sampler_keys_in(_SOURCE.replace("{extra}", "pass")) == {"model", "reverse_dc"}


@pytest.mark.parametrize(
    "extra",
    [
        'sampler_kwargs.update({"noise_order": 1})',
        "sampler_kwargs = {**base}",
        "_fill(sampler_kwargs)",
        "sampler_kwargs[key] = 1",
    ],
)
def test_a_route_the_key_reader_cannot_see_fails(extra):
    """PLANTED: a kwarg added through update(), a ** merge, a helper or a computed key
    would shrink the production key set in silence and hide drift."""
    mod = _harness()
    with pytest.raises(RuntimeError, match="sampler_kwargs"):
        mod.sampler_keys_in(_SOURCE.replace("{extra}", extra))


def test_a_kwarg_production_adds_later_fails_the_harness(monkeypatch):
    """PLANTED: the generator gains a sampler kwarg the harness has never heard of."""
    mod = _harness()
    grown = mod.production_sampler_keys() | {"a_new_production_knob"}
    monkeypatch.setattr(mod, "production_sampler_keys", lambda: grown)
    with pytest.raises(RuntimeError, match="a_new_production_knob"):
        _recorded_sampler_kwargs(mod, monkeypatch, _ARMS / "experiment_11_kspace_cold_diffusion.yaml")


def test_the_phantom_sits_on_m4raw_support_at_the_committed_sigma(tmp_path, monkeypatch):
    """PLANTED: the phantom's median |k| was ~0.029 against sigma ~5.3, and no
    measured_lines reached the loop, so the budget and the guard went unexercised."""
    mod = _harness()
    support = mod.acquired_support(256)
    assert int(support.sum()) == 195 and not support[0] and not support[-1]
    seen: list = []

    class _Sampler:
        def sample(self, meas, mask, *, start_timestep, measured_lines):
            seen.append((meas, mask, measured_lines))
            return meas

    monkeypatch.setattr(mod, "build_sampler", lambda *a, **k: (_Sampler(), "stub"))
    path = _guard_arm(tmp_path, guard_radius=3.0, noise_sigma_source="committed")
    mod.run_arm(path, coils=4)
    meas, mask, lines = seen[0]
    assert lines is not None and lines.shape[0] == 1
    assert int(lines.sum()) == round(lines.shape[-1] * 195 / 256)
    # The rung mask counts R over the acquired lines only.
    plane = lines[:, None, None, :] if mask.shape[-1] == lines.shape[-1] else lines[:, None, :, None]
    assert not bool((mask.bool() & ~plane).any())
    k = mod.linear_kspace(meas, log_scaled=False).abs()
    acquired = k[k > 0]
    sigma = mod.raw_sigma(path)
    assert float(acquired.max()) > 10 * sigma  # the centre stands well clear of the noise
