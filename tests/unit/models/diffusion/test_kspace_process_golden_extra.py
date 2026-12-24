"""Second characterisation set for ``kspace_process`` ahead of its split (wave 4, PR A0).

Pins what ``test_kspace_process_golden`` does not reach: the band-local clip reference,
the seeded reverse noise, the integrity check, trajectories and start timesteps, an
``OffGridPrefixProcess`` subclass (each override must fire when called from the
process's own code), the acceleration-block resolver, dynamic masks and the report
functions. Regenerate with ``SPECTRAMR_REGEN_GOLDEN=1`` only for an intended change.
"""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.models.diffusion.kspace_process import (
    KSpaceUndersamplingProcess,
    SamplingSurfaces,
    resolve_undersampling_kwargs,
)
from spectramr.models.diffusion.offgrid_prefix_process import OffGridPrefixProcess
from tests.fixtures.golden_compare import check_golden, mask_bits, tensor_digest
from tests.unit.models.diffusion._sampler_over_process import sampler_over
from tests.unit.models.diffusion.test_kspace_process_golden import (
    MODE_KNOBS,
    PROCESSES,
    T,
    _Denoiser,
    _kspace,
    _process,
)

LOOPS = ("additive", "replace_freeze", "replace_freeze_dc")


class _Loud(_Denoiser):
    """The golden stub with a constant offset, so unmeasured bins exceed the magnitude ceiling."""

    def __init__(self, process, offset: float) -> None:
        super().__init__(process)
        self.offset = offset

    def forward(self, x, t, **kw):
        return super().forward(x, t, **kw) + self.offset


def _run(
    mode: str,
    *,
    start: int = T - 2,
    trajectory: bool = False,
    seed_t: int = T - 2,
    offset: float = 0.0,
    **kw,
):
    process = _process("density_nested_pe").eval()
    model = _Loud(process, offset).eval()
    sampler = sampler_over(
        model,
        num_timesteps=T,
        sampling_steps=6,
        reverse_mode=mode,
        reverse_clip_ratio=1.3,
        kspace_log_scaled=False,
        **MODE_KNOBS.get(mode, {}),
        **kw,
    )
    full = _kspace(seed=1)
    _, mask = process.q_sample(full, torch.full((2,), seed_t, dtype=torch.long))
    torch.manual_seed(0)
    out = sampler.sample(full * mask, mask, return_trajectory=trajectory, start_timestep=start)
    record: dict = {
        "calls": model.calls,
        "inputs": model.inputs,
        "schedule": list(sampler.last_schedule),
        "integrity_steps": sampler.last_integrity_steps_verified,
        "effective": sampler.last_effective_steps,
        "skipped": sampler.last_skipped_steps,
        "terminal": sampler.last_terminal_step,
    }
    if trajectory:
        out, steps = out
        record["trajectory"] = [tensor_digest(s) for s in steps]
    record["output"] = tensor_digest(out)
    return record


@pytest.mark.parametrize("mode", LOOPS[1:])
@pytest.mark.parametrize("reference", ["global_max", "band_local"])
def test_clip_reference_golden(mode: str, reference: str) -> None:
    record = _run(mode, offset=6.0, clip_reference=reference)
    assert (
        record["output"]
        != _run(
            mode,
            offset=6.0,
            clip_reference="band_local" if reference == "global_max" else "global_max",
        )["output"]
    ), "the two references must differ when the ceiling binds"
    check_golden(f"kspace_process/extra_clip_{mode}_{reference}.json", record)


@pytest.mark.parametrize("mode", LOOPS)
def test_seeded_reverse_noise_golden(mode: str) -> None:
    record = _run(mode, sampler_sigma=0.05, sampler_seed=7)
    assert record["output"] != _run(mode)["output"], "sigma > 0 must change the output"
    assert record["output"] == _run(mode, sampler_sigma=0.05, sampler_seed=7)["output"]
    check_golden(f"kspace_process/extra_noise_{mode}.json", record)


@pytest.mark.parametrize("mode", LOOPS[1:])
def test_integrity_check_golden(mode: str) -> None:
    record = _run(mode, integrity_check="raise")
    assert record["integrity_steps"] > 0
    check_golden(f"kspace_process/extra_integrity_{mode}.json", record)


@pytest.mark.parametrize("mode", LOOPS)
def test_trajectory_and_start_timestep_golden(mode: str) -> None:
    check_golden(
        f"kspace_process/extra_trajectory_{mode}.json",
        _run(mode, start=T - 3, trajectory=True, seed_t=T - 3),
    )


#: Spy log of every override that fired, keyed by method name.
_FIRED: list[str] = []


def _spied(name: str):
    def method(self, *a, **k):
        _FIRED.append(name)
        return getattr(OffGridPrefixProcess, name)(self, *a, **k)

    return method


class _SpyPrefix(OffGridPrefixProcess):
    """Sixteen fixed trajectory points; each override records that it was reached."""

    total_units = 16
    samples_per_unit = 1

    def _build_trajectory(self):
        k = torch.arange(16, dtype=torch.float32)
        return torch.stack([math.pi * torch.sin(2.3 * k) * 0.9, math.pi * torch.cos(1.7 * k) * 0.9])

    def _build_dcf(self, traj, sample_masks):
        return torch.ones(sample_masks.shape)

    def _prefix_budget(self):
        return torch.tensor([16, 8, 4, 2])

    cascade_batch_masks = _spied("cascade_batch_masks")
    describe_ladder = _spied("describe_ladder")
    inert_step_report = _spied("inert_step_report")
    nesting_leak_report = _spied("nesting_leak_report")
    mask_at = _spied("mask_at")
    q_sample = _spied("q_sample")


def test_off_grid_subclass_overrides_fire_from_the_base_code() -> None:
    _FIRED.clear()
    proc = _SpyPrefix(
        im_size=(16, 16),
        num_timesteps=4,
        max_acceleration=8.0,
        schedule_kwargs={"acceleration_range": [1.0, 2.0, 4.0, 8.0]},
    )
    _FIRED.clear()
    x = torch.randn(2, 4, 16, 16, generator=torch.Generator().manual_seed(3))
    torch.manual_seed(0)
    x_t, masks = proc.q_sample(x, torch.tensor([3, 1]))
    record = {
        "x_t": tensor_digest(x_t),
        "masks": mask_bits(masks),
        "ladder": [list(map(float, row)) for row in proc.describe_ladder((16, 16))],
        "leaks": proc.nesting_leak_report((16, 16)),
        "inert": proc.inert_step_report((16, 16)),
        "certification": proc.schedule_certification_report((16, 16), x),
        "defects": proc.declared_ladder_defects((16, 16)),
        "mask_at": [mask_bits(proc.mask_at(t, (16, 16))) for t in range(4)],
        "cascade": mask_bits(proc.cascade_batch_masks(torch.tensor([3, 2, 1]), (16, 16), x.device)),
    }
    record["fired"] = sorted(set(_FIRED))
    assert record["fired"] == sorted(
        [
            "q_sample",
            "describe_ladder",
            "nesting_leak_report",
            "inert_step_report",
            "mask_at",
            "cascade_batch_masks",
        ]
    )
    check_golden("kspace_process/extra_offgrid_subclass.json", record)


ACCEL_BLOCKS = {
    "empty": ({}, None),
    "plain": ({"max_acceleration": 8.0, "center_fraction": 0.1}, None),
    "step_range": (
        {"schedule_type": "step", "acceleration_range": [2.0, 4.0, 8.0], "max_acceleration": 8.0},
        None,
    ),
    "phase_axis": ({"mask_direction": "phase", "mask_type": "density_nested"}, -2),
    "phase_no_axis": ({"mask_direction": "phase", "mask_type": "density_nested"}, None),
    "readout_axis": ({"mask_direction": "readout", "mask_type": "density_nested"}, -1),
    "nested": ({"enforce_nested": True, "nested_tolerance": 0.1}, None),
    "dynamic": ({"enable_dynamic_mask": True, "train_identity_rung": True}, None),
    "density": ({"schedule_kwargs": {"density_power": 1.2}}, None),
    "schedule_power": ({"schedule_type": "power_law", "schedule_power": 0.5}, None),
    "seeded_zero": ({"seed": 0, "center_fraction": 0.0}, None),
}


def _resolved(block: dict, axis):
    try:
        return resolve_undersampling_kwargs(block, None, phase_encode_axis=axis)
    except ValueError as err:
        return {"raised": str(err)[:160]}


def test_undersampling_resolution_table_golden() -> None:
    table = {name: _resolved(block, axis) for name, (block, axis) in ACCEL_BLOCKS.items()}
    conflict = {"mask_direction": "phase"}
    try:
        resolve_undersampling_kwargs(conflict, {"phase_encode_axis": -1}, phase_encode_axis=-2)
        table["axis_conflict"] = {"raised": None}
    except ValueError as err:
        table["axis_conflict"] = {"raised": str(err)[:160]}
    try:
        resolve_undersampling_kwargs({"max_acceleration": 4.0}, {"max_acceleration": 8.0})
        table["field_conflict"] = {"raised": None}
    except ValueError as err:
        table["field_conflict"] = {"raised": str(err)[:160]}
    table["surfaces_read"] = {
        "declared": sorted(SamplingSurfaces.read({"seed": 3}, {"mask_seed": 3}).declared)
    }
    check_golden("kspace_process/extra_resolution_table.json", table)


def test_dynamic_mask_q_sample_golden() -> None:
    proc = KSpaceUndersamplingProcess(
        num_timesteps=T, seed=42, enable_dynamic_mask=True, **PROCESSES["variable_density"]
    )
    x = torch.randn(3, 4, 32, 32, generator=torch.Generator().manual_seed(5))
    t = torch.tensor([T - 1, 3, 1])
    out = {}
    for step in (None, 4):
        torch.manual_seed(0)
        x_t, masks = proc.q_sample(x, t, step=step)
        out[f"step_{step}"] = {"x_t": tensor_digest(x_t), "masks": mask_bits(masks)}
    check_golden("kspace_process/extra_dynamic_masks.json", out)


@pytest.mark.parametrize("name", sorted(PROCESSES))
def test_report_functions_golden(name: str) -> None:
    proc = _process(name)
    x = _kspace(seed=2)
    shape = (32, 32)
    check_golden(
        f"kspace_process/extra_reports_{name}.json",
        {
            "ladder": [list(map(float, r)) for r in proc.describe_ladder(shape)],
            "defects": proc.declared_ladder_defects(shape),
            "defects_acquired": proc.declared_ladder_defects(shape, acquired=[2, 3, 6]),
            "defects_support": proc.declared_ladder_defects(
                shape, acquired=[2, 6, 12], support_dim=-1
            ),
            "leaks": proc.nesting_leak_report(shape),
            "inert": proc.inert_step_report(shape),
            "energy": proc.removed_line_energy_stats(shape, x),
            "certification": proc.schedule_certification_report(shape, x),
            "floor": proc.min_meaningful_timestep(),
        },
    )
