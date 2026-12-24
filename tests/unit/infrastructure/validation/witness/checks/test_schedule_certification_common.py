"""``build_process_from_config`` builds one process per distinct construction.

Paired with
``src/spectramr/infrastructure/validation/witness/checks/schedule_certification_common.py``.

Three witnesses ask for a process from the same config on every run --
``schedule_allocation_checks:50``, ``schedule_nesting_checks:48`` and
``schedule_nesting_checks:122``. Un-memoised, each built its own
``KSpaceUndersamplingProcess``, and each of those built a mask generator whose
accelerator logs ``Creating Accelerator: ... | Params: {...}`` at INFO on first
use. A single-owner run therefore printed that line once per witness that
materialised a mask, with byte-identical params -- which reads as duplicated
construction somewhere in the training path and sent the #2056 investigation at
the wrong pair for a while.
"""

from __future__ import annotations

import logging

import pytest

from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
    _PROCESS_MEMO,
    _timesteps,
    build_process_from_config,
)

_SAMPLING_LOGGER = "spectramr.infrastructure.physics.sampling"


def _doc(max_acceleration: float = 32.0, timesteps: int = 29) -> dict:
    """An experiment_11-shaped cold-diffusion config, as the witness sees it."""
    return {
        "model": {"model_type": "kspace_cold_diffusion"},
        "training": {"diffusion": {"timesteps": timesteps}},
        "undersampling": {
            "acceleration_type": "density_nested",
            "base_acceleration": 1.0,
            "max_acceleration": max_acceleration,
            "center_fraction": 0.08,
            "min_center_fraction": 0.02,
            "mask_seed": 42,
        },
    }


@pytest.fixture(autouse=True)
def _clear_memo():
    """The memo is module-level, so a stale entry would make any test vacuous."""
    _PROCESS_MEMO.clear()
    yield
    _PROCESS_MEMO.clear()


def test_the_same_config_yields_the_same_process():
    """THE pin. Three witnesses, one construction."""
    first = build_process_from_config(_doc())
    second = build_process_from_config(_doc())
    third = build_process_from_config(_doc())
    assert first is second is third


def test_one_accelerator_is_logged_however_many_witnesses_ask(caplog):
    """The observable the cluster log showed: the line appears once, not twice.

    Materialising is what logs, so each process is asked for its accelerator --
    three separate processes would print three times with identical params.
    """
    with caplog.at_level(logging.INFO, logger=_SAMPLING_LOGGER):
        for _ in range(3):
            process = build_process_from_config(_doc())
            process.mask_generator._get_accelerator(process.mask_type)

    created = [r for r in caplog.records if "Creating Accelerator" in r.getMessage()]
    assert len(created) == 1, f"expected one accelerator, got {len(created)}"


def test_configs_that_resolve_differently_do_not_share():
    """Anti-vacuity: a memo that returned one process for everything would pass
    the two tests above and silently certify the wrong ladder."""
    a = build_process_from_config(_doc(max_acceleration=32.0))
    b = build_process_from_config(_doc(max_acceleration=8.0))
    assert a is not b
    assert a.max_accel == 32.0
    assert b.max_accel == 8.0


def test_the_timestep_count_is_part_of_the_key():
    """Two arms can declare one ladder over different horizons."""
    a = build_process_from_config(_doc(timesteps=29))
    b = build_process_from_config(_doc(timesteps=1000))
    assert a is not b
    assert (a.num_timesteps, b.num_timesteps) == (29, 1000)


def test_a_non_cold_diffusion_config_still_builds_nothing():
    """The guard runs before the memo, so it cannot cache a ``None``."""
    doc = _doc()
    doc["model"]["model_type"] = "unet"
    assert build_process_from_config(doc) is None


@pytest.mark.parametrize(
    ("doc", "expected"),
    [
        # The builder injects training.diffusion.timesteps over a disagreeing copy (#2468).
        ({"model": {"model_kwargs": {"timesteps": 1000}}, "training": {"diffusion": {"timesteps": 29}}}, 29),
        # A declared block without the key takes the schema default, not the model_kwargs copy.
        ({"model": {"model_kwargs": {"timesteps": 29}}, "training": {"diffusion": {}}}, 1000),
        # Without the block the generator reads its own copy.
        ({"model": {"model_kwargs": {"timesteps": 31}}}, 31),
        # And with neither, the generator's default -- never a witness-local literal.
        ({"model": {"model_kwargs": {}}}, 1000),
    ],
)
def test_the_horizon_follows_the_builder(doc, expected):
    assert _timesteps(doc) == expected


def test_a_rician_forward_process_has_no_mask_ladder_to_certify():
    """Planted: a Rician arm reads no cascade, so the schedule witnesses do not apply."""
    doc = _doc()
    doc["training"]["diffusion"]["degradation"] = "rician"
    assert build_process_from_config(doc) is None


def test_a_declared_mask_degradation_still_builds_the_ladder():
    doc = _doc()
    doc["training"]["diffusion"]["degradation"] = "kspace_mask"
    assert build_process_from_config(doc) is not None


def test_the_gaussian_cold_diffusion_wrapper_has_no_ladder():
    """``cold_diffusion`` noises by q_sample; only the mask-cascade generators are certified."""
    doc = _doc()
    doc["model"]["model_type"] = "cold_diffusion"
    assert build_process_from_config(doc) is None
    assert build_process_from_config(_doc()) is not None


_C0 = "experiments/inprogress/kspace_filling/relaunch_c0/experiment_11_c0.yaml"


def _ladder(process) -> dict:
    return process.mask_generator.applied_record()


def test_the_audit_surface_certifies_the_runtime_ladder():
    """Rule 15 plant: a schema rebuilt from the audit dump marks every default declared.

    C0 declares density_power, so the plant drops it: the dump-only path then certifies
    the schema's 2.0 while the generator trains on the resolver's 1.6, and the
    settings-backed path must equal the runtime one.
    """
    from pathlib import Path

    import yaml

    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
        subject_settings,
    )
    from spectramr.infrastructure.validation.witness.subject import WitnessSubject
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

    raw = yaml.safe_load((Path(__file__).resolve().parents[6] / _C0).read_text())
    del raw["undersampling"]["density_power"]
    settings = TrainingSettings.settings_from_dict(raw)
    runtime = resolve_undersampling_kwargs(
        settings.undersampling,
        dict(settings.model.model_kwargs),
        phase_encode_axis=settings.data.acquisition.phase_encode_axis,
    )
    subject = WitnessSubject.for_audit(_C0, settings)
    assert subject_settings(subject) is settings
    assert subject_settings(WitnessSubject.for_ci(_C0, {})) is None

    _PROCESS_MEMO.clear()
    audited = _ladder(build_process_from_config(subject.raw_config, subject_settings(subject)))
    _PROCESS_MEMO.clear()
    dump_only = _ladder(build_process_from_config(subject.raw_config))
    assert audited["density_power"] == runtime["schedule_kwargs"]["density_power"] == 1.6
    assert dump_only["density_power"] == 2.0  # the planted divergence the fix removes


def test_an_off_grid_arm_builds_its_own_process_not_a_cartesian_one(monkeypatch) -> None:
    """The nc_graph arm's audit process is the spoke process with the arm's trajectory."""
    from pathlib import Path

    import yaml

    from spectramr.models.diffusion import forward_process_registry as reg

    built: dict = {}

    def _capture(name, **kwargs):
        built.update(name=name, **kwargs)
        return object()

    monkeypatch.setattr(reg, "build_forward_process", _capture)
    arm = "experiments/inprogress/kspace_filling/nc_graph/experiment_43_nc_control_gridded.yaml"
    doc = yaml.safe_load((Path(__file__).resolve().parents[6] / arm).read_text())
    _PROCESS_MEMO.clear()
    try:
        build_process_from_config(doc)
    finally:
        _PROCESS_MEMO.clear()
    assert built["name"] == "golden_angle_spokes"
    assert (built["num_spokes"], built["samples_per_spoke"]) == (402, 512)
    assert built["im_size"] == (256, 256) and built["kspace_log_scaled"] is True
    assert reg._MEMBERS["golden_angle_spokes"][1] == "NonCartesianSpokeProcess"


def test_release_empties_the_memo_and_bootstrap_calls_it_after_the_witnesses():
    """The twins live for the health check and the bootstrap witnesses, not the run."""
    import inspect

    from spectramr import bootstrap
    from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
        release_process_memo,
    )

    assert build_process_from_config(_doc()) is not None and len(_PROCESS_MEMO) == 1
    release_process_memo()
    assert len(_PROCESS_MEMO) == 0
    source = inspect.getsource(bootstrap.build_container)
    assert source.index("run_witnesses(_subject") < source.index("release_process_memo()")
