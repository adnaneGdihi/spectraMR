"""The cross-field checks of ``data.scanner_twin``, in the order they run: a later check may rely on
what an earlier one refused."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from spectramr.config.schemas.data.scanner_twin_cine import check_cine
from spectramr.config.schemas.data.scanner_twin_coils import check_coil_counts, check_coil_kinds
from spectramr.config.schemas.data.scanner_twin_connected_body import check_connected_body
from spectramr.config.schemas.data.scanner_twin_contrast_sets import check_contrast_sets
from spectramr.config.schemas.data.scanner_twin_course import check_course
from spectramr.config.schemas.data.scanner_twin_csf import check_csf
from spectramr.config.schemas.data.scanner_twin_draw import check_draws
from spectramr.config.schemas.data.scanner_twin_draw_patient import (
    check_head_height,
    check_patient_options,
)
from spectramr.config.schemas.data.scanner_twin_families import check_families
from spectramr.config.schemas.data.scanner_twin_fat import check_fat_pulse, check_fat_spectrum
from spectramr.config.schemas.data.scanner_twin_fibres import check_fibres
from spectramr.config.schemas.data.scanner_twin_flow_field import check_flow_field
from spectramr.config.schemas.data.scanner_twin_flow_volume import check_flow_volume
from spectramr.config.schemas.data.scanner_twin_functional import check_functional
from spectramr.config.schemas.data.scanner_twin_generators import check_generators
from spectramr.config.schemas.data.scanner_twin_geometry import check_geometry
from spectramr.config.schemas.data.scanner_twin_grid import check_grid
from spectramr.config.schemas.data.scanner_twin_head import check_head
from spectramr.config.schemas.data.scanner_twin_heart import check_heart
from spectramr.config.schemas.data.scanner_twin_heldout import check_heldout_scanners
from spectramr.config.schemas.data.scanner_twin_implants import check_implants
from spectramr.config.schemas.data.scanner_twin_inserted import check_inserted_lesions
from spectramr.config.schemas.data.scanner_twin_kinds import check_item_options
from spectramr.config.schemas.data.scanner_twin_labelled import check_labelled
from spectramr.config.schemas.data.scanner_twin_line_terms import (
    check_errors,
    check_line_terms,
)
from spectramr.config.schemas.data.scanner_twin_lines import check_phase_encode_axis
from spectramr.config.schemas.data.scanner_twin_magnet import check_magnet
from spectramr.config.schemas.data.scanner_twin_magnetic_tissue import check_magnetic_tissue
from spectramr.config.schemas.data.scanner_twin_measured import check_measured
from spectramr.config.schemas.data.scanner_twin_mix import check_item_mix
from spectramr.config.schemas.data.scanner_twin_patient_field import check_patient_field
from spectramr.config.schemas.data.scanner_twin_patient_options import check_patient_structure
from spectramr.config.schemas.data.scanner_twin_patients import check_classes, check_patients
from spectramr.config.schemas.data.scanner_twin_phase_contrast import check_phase_contrast
from spectramr.config.schemas.data.scanner_twin_physiology import check_body
from spectramr.config.schemas.data.scanner_twin_protocol_checks import check_protocols
from spectramr.config.schemas.data.scanner_twin_published import check_published
from spectramr.config.schemas.data.scanner_twin_pulses import check_pulses
from spectramr.config.schemas.data.scanner_twin_quantity import check_quantity
from spectramr.config.schemas.data.scanner_twin_receive import check_receive
from spectramr.config.schemas.data.scanner_twin_reception import check_reception
from spectramr.config.schemas.data.scanner_twin_rodent import check_rodents
from spectramr.config.schemas.data.scanner_twin_saturation import check_saturation
from spectramr.config.schemas.data.scanner_twin_scan import check_scan
from spectramr.config.schemas.data.scanner_twin_session_drift import check_session_drift
from spectramr.config.schemas.data.scanner_twin_spin_check import check_spin_physics
from spectramr.config.schemas.data.scanner_twin_target_scan import check_target_scan
from spectramr.config.schemas.data.scanner_twin_task import check_task
from spectramr.config.schemas.data.scanner_twin_tissue import (
    check_r2_prime,
    check_target_protocol,
    check_tissue,
    resolve_dephasing,
)
from spectramr.config.schemas.data.scanner_twin_tracer import check_tracer
from spectramr.config.schemas.data.scanner_twin_trajectories import check_trajectories
from spectramr.config.schemas.data.scanner_twin_vessels import check_slab_blood
from spectramr.config.schemas.data.scanner_twin_volume import check_volume

__all__ = ["CHECKS", "check_references"]

CHECKS: tuple[Callable[[Any], None], ...] = (
    check_grid,
    check_protocols,
    check_trajectories,
    check_classes,
    check_measured,
    check_scan,
    check_labelled,
    check_head,
    check_heldout_scanners,
    check_item_options,
    check_volume,
    check_errors,
    check_line_terms,
    check_magnet,
    check_pulses,
    check_families,
    check_phase_contrast,
    check_csf,
    check_flow_field,
    check_flow_volume,
    check_functional,
    check_patients,
    check_course,
    check_body,
    check_heart,
    check_cine,
    check_patient_field,
    check_fat_pulse,
    check_fat_spectrum,
    check_geometry,
    check_slab_blood,
    check_generators,
    check_tissue,
    check_inserted_lesions,
    check_magnetic_tissue,
    check_implants,
    check_published,
    check_fibres,
    check_r2_prime,
    check_phase_encode_axis,
    check_coil_counts,
    check_reception,
    check_receive,
    check_session_drift,
    check_target_protocol,
    check_target_scan,
    check_patient_options,
    check_connected_body,
    check_patient_structure,
    check_head_height,
    check_draws,
    check_coil_kinds,
    check_contrast_sets,
    check_item_mix,
    check_task,
    check_saturation,
    check_spin_physics,
    check_tracer,
    check_quantity,
    check_rodents,
)


def check_references(config: Any) -> None:
    """Raise on the first setting that does not fit the others, then set the default they decide."""
    for check in CHECKS:
        check(config)
    resolve_dephasing(config)
