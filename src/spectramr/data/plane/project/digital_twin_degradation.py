"""``DigitalTwinDegradation`` as a Rust stage (``transforms::project::digital_twin``). The constructor keeps the owner's signature and reads the plan
off its twin once (``digital_twin_plan``), so ``_get_effective_cf`` stays the one owner of every
stage's severity; the stage lays out the volume, round-trips the FFT pair and draws one master seed
per sample. Draws equal the owner's in distribution only. Refused by name:
``degradation_only=False`` (markers, coil-map RSS), a ``multislice_2d`` or
``volume_3d`` profile, and what ``twin_plan`` refuses.
"""

from __future__ import annotations

from typing import Any

from spectramr.core.voxel_spacing import VOXEL_SPACING_KEY, batch_voxel_spacing
from spectramr.data.plane._native import native
from spectramr.data.plane.project.digital_twin_plan import twin_plan
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.pe_layout import check_pe_axis
from spectramr.data.stage_common import stage_records
from spectramr.infrastructure.physics.degradations.geometry import AcquisitionMode
from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider
from spectramr.infrastructure.physics.digital_twin.voxel_spacing import (
    mean_in_plane_mm,
    resolve_voxel_spacing,
    uniform_row,
    warn_default_spacing,
)


class DigitalTwinDegradation(Transform):
    _plane_options = NativeStage._plane_options

    def __init__(
        self,
        simulator: Any,
        degradation_only: bool = True,
        *,
        pe_axis: str,
        pe_axis_source: str = "caller",
        run_seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # On the instance, not a NativeStage: a chain then runs apply_transform, which reads
        # the per-sample voxel size.
        self._plane_stage = "DigitalTwinDegradation"
        check_pe_axis(pe_axis)
        twin = simulator.ran if isinstance(simulator, TwinProvider) else simulator
        geometry = getattr(twin, "acquisition_geometry", None)
        if geometry is not None and geometry.mode is AcquisitionMode.VOLUME_3D:
            raise ValueError(
                "DigitalTwinDegradation cannot run a volume_3d profile: the raw k-space it "
                "reads is multislice (D is the slice index, not kz). Declare slice_2d."
            )
        self.simulator = simulator
        self.degradation_only = degradation_only
        self.pe_axis = pe_axis
        self.pe_axis_source = pe_axis_source
        self.run_seed = run_seed
        self.plan_stages, self.plan_levels = twin_plan(twin, degradation_only=degradation_only)

    def apply_transform(self, subject: Any) -> Any:
        return native.plane_stage_apply(self, subject, self._spacing_overrides(subject))

    _plane_native_apply = apply_transform

    def _spacing_overrides(self, subject: Any) -> dict[str, Any] | None:
        """The stage options the subject's voxel stamp changes, or ``None``."""
        if all(name != "motion" for name, _ in self.plan_stages):
            return None
        rows = batch_voxel_spacing(subject)
        spacing, source = resolve_voxel_spacing(
            self.simulator.voxel_spacing_source,
            self.simulator.declared_voxel_spacing_mm,
            None if rows is None else uniform_row(rows, VOXEL_SPACING_KEY),
        )
        warn_default_spacing(source, self.simulator.arm_name)
        voxel_mm = mean_in_plane_mm(spacing)
        if voxel_mm == self.plan_levels["motion_voxel_mm"]:
            return None
        return {"plan_levels": {**self.plan_levels, "motion_voxel_mm": voxel_mm}}

    applied_record = stage_records.digital_twin_record
