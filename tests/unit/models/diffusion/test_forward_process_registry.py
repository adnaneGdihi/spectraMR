"""Contract tests for the forward-process registry."""

from __future__ import annotations

import pytest

from spectramr.models.diffusion import forward_process_registry as reg


def test_both_acquisition_models_are_reachable_by_name() -> None:
    """An arm selects its acquisition through these names."""
    names = reg.list_forward_processes()
    assert "cartesian_mask" in names
    assert "golden_angle_spokes" in names


def test_a_partially_filled_registry_is_repaired_not_short_circuited() -> None:
    """Planted violation for the partial-registry shape (non-negotiable 15).

    Guarding population on ``if FORWARD_PROCESS_REGISTRY:`` returns as soon as
    ONE entry is present, leaving the rest missing and the registry reading
    plausibly-but-partly full -- the failure ``.claude/rules/registries.md``
    records for the model registry. Leave exactly one entry behind and assert
    the next call restores the other.
    """
    saved = dict(reg.FORWARD_PROCESS_REGISTRY)
    try:
        reg.FORWARD_PROCESS_REGISTRY.clear()
        reg.FORWARD_PROCESS_REGISTRY["cartesian_mask"] = saved["cartesian_mask"]
        restored = reg.list_forward_processes()
        assert set(restored) >= {"cartesian_mask", "golden_angle_spokes"}, (
            f"one population call yielded only {restored}; population is "
            f"short-circuiting on a non-empty registry"
        )
    finally:
        reg.FORWARD_PROCESS_REGISTRY.clear()
        reg.FORWARD_PROCESS_REGISTRY.update(saved)


def test_an_empty_registry_is_rebuilt_from_this_module_alone() -> None:
    """Recovery must not depend on re-running an import side effect.

    Python caches modules, so a decorator-populated registry that loses every
    entry can never be refilled. Naming the members in the registry makes this
    recoverable, and this is the test that holds it that way.
    """
    saved = dict(reg.FORWARD_PROCESS_REGISTRY)
    try:
        reg.FORWARD_PROCESS_REGISTRY.clear()
        assert set(reg.list_forward_processes()) == set(saved)
    finally:
        reg.FORWARD_PROCESS_REGISTRY.clear()
        reg.FORWARD_PROCESS_REGISTRY.update(saved)


def test_an_unknown_name_raises_and_names_the_alternatives() -> None:
    """No silent fallback to Cartesian acquisition (non-negotiable 3)."""
    with pytest.raises(ValueError, match="Unknown process type"):
        reg.build_forward_process("no_such_acquisition")


def test_every_declared_member_resolves() -> None:
    """A member naming a class that moved would raise here, not at build time."""
    for name in reg._MEMBERS:
        assert name in reg.list_forward_processes()
        assert isinstance(reg.FORWARD_PROCESS_REGISTRY[name], type)


def test_build_returns_the_registered_class() -> None:
    """The name resolves to the acquisition it advertises."""
    process = reg.build_forward_process(
        "golden_angle_spokes",
        num_spokes=128,
        samples_per_spoke=64,
        im_size=(32, 32),
        num_timesteps=4,
        max_acceleration=16.0,
        base_acceleration=1.0,
        schedule_kwargs={"acceleration_range": [1.0, 2.0, 4.0, 16.0]},
    )
    assert type(process).__name__ == "NonCartesianSpokeProcess"


def test_an_off_grid_process_takes_the_matrix_and_log_state() -> None:
    kw = reg.off_grid_forced_kwargs("golden_angle_spokes", {"im_size": 32}, kspace_log_scaled=True)
    assert kw == {"im_size": (32, 32), "kspace_log_scaled": True}
    assert reg.off_grid_forced_kwargs("cartesian_mask", {"im_size": 32}, kspace_log_scaled=True) == {}
    with pytest.raises(ValueError, match="needs"):
        reg.off_grid_forced_kwargs("golden_angle_spokes", {}, kspace_log_scaled=False)


@pytest.mark.parametrize(
    ("process", "knob"),
    [
        ("golden_angle_spokes", "num_spokes"),
        ("golden_angle_spokes", "least_squares_iterations"),
        ("golden_angle_spiral", "num_interleaves"),
        ("golden_angle_spiral", "least_squares_iterations"),
        ("cartesian_mask", "forward_noise_sigma"),
    ],
)
def test_each_process_declares_its_own_knobs_and_refuses_another_processes(process, knob) -> None:
    model = reg.process_params_model(process)
    assert knob in model.model_fields
    assert "max_acceleration" not in model.model_fields
    with pytest.raises(ValueError):
        model.model_validate({"not_a_knob": 1})


def test_a_cartesian_process_refuses_an_off_grid_knob() -> None:
    with pytest.raises(ValueError):
        reg.process_params_model("cartesian_mask").model_validate({"num_spokes": 8})


def test_the_forced_keys_cover_everything_the_undersampling_resolver_returns() -> None:
    from spectramr.models.diffusion.forward_process_params import PROCESS_FORCED
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

    resolved = resolve_undersampling_kwargs({}, {"mask_direction": "phase"}, phase_encode_axis=-1)
    assert set(resolved) <= PROCESS_FORCED
