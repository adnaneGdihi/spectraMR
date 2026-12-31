"""``data.scanner_twin.spin_physics`` in the terms of ``spectramr_io.spin_physics``. SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from spectramr.core.native_extension import extension_submodule
from spectramr.core.saturation_scan import pools_of

__all__ = ["history_of", "label_of", "path_of", "physics", "pools_for"]

_USER = "data.scanner_twin.spin_physics needs a spectramr_io with the spin physics of a play"


def _library(module: str, *names: str) -> Any:
    return extension_submodule(_USER, module, names)


def _exchange(maps: Any, row: Any) -> Any:
    make = _library("spin_compartments", "exchanging_pools").exchanging_pools
    return make(maps, pools_of(maps, row))


def _fibres(maps: Any, row: Any) -> Any:
    micro = _library("tissue_fibres", "Microstructure").Microstructure(
        layout=row.layout, populations=row.populations, axon_share=row.axon_share,
        kurtosis=row.kurtosis, axon_radius_um=row.axon_radius_um, cells=row.cells,
        timing=row.gradient_ms,
    )  # fmt: skip
    return _library("spin_compartments", "fibre_compartments").fibre_compartments(
        maps, micro, residence_ms=row.residence_ms, dispersion=row.dispersion, t1_ms=row.t1_ms,
        t2_ms=row.t2_ms,
    )  # fmt: skip


def _perfused(maps: Any, row: Any) -> Any:
    return _library("spin_compartments", "perfused_pools").perfused_pools(
        maps, fraction=row.fraction, d_star=row.d_star, t1_ms=row.t1_ms, t2_ms=row.t2_ms,
        residence_ms=row.residence_ms,
    )  # fmt: skip


def _tensor(maps: Any, row: Any) -> Any:
    del row
    seed = maps.record.get("patient_seed", maps.record.get("seed"))
    tensor = _library("tissue_micro", "diffusion_tensor").diffusion_tensor(maps, seed)
    return _library("spin_compartments", "tensor_pool").tensor_pool(maps, tensor)


#: ``pools.kind`` to ``(maps of one layer, block) -> CellPools``.
_POOLS: dict[str, Callable[[Any, Any], Any]] = {
    "exchange": _exchange, "fibres": _fibres, "perfused": _perfused, "tensor": _tensor,
}  # fmt: skip


def pools_for(maps: Any, row: Any) -> Any:
    """The ``CellPools`` of the block ``pools`` for one layer; None without a block."""
    return None if row is None else _POOLS[row.kind](maps, row)


def label_of(maps: Any, row: Any, protocol: Any, excitations_s: Any, *, cbf: Any = None) -> Any:
    """The ``LabelledBlood`` of a protocol with ``asl``, labelled before each of ``excitations_s``. ``cbf`` is the
    flow of each tissue where ``row`` states none; None: the library's own."""
    kinetics = _library("perfusion_kinetics", "Labelling", "asl_series")
    blood = _library("tissue_flow", "T1_BLOOD").T1_BLOOD
    labelling = kinetics.Labelling(
        delays_s=(protocol.asl_delay_s,), label_s=protocol.asl_label_s, kind=row.kind,
        efficiency=row.efficiency,
    )  # fmt: skip
    # It refuses a field without a T1 of blood and gives the flow and arrival of each cell.
    flow = row.cbf
    if (
        flow is None and cbf is not None
    ):  # the table of every patient; it takes the tissues of this one
        flow = {name: value for name, value in cbf.items() if name in maps.label_names}
    truth = kinetics.asl_series(maps, labelling, cbf=flow, transit_s=row.transit_s)
    before = protocol.asl_delay_s + (
        protocol.asl_label_s if row.kind == "pseudo_continuous" else 0.0
    )
    return _library("spin_physics", "LabelledBlood").LabelledBlood(
        tuple(float(t) - before for t in excitations_s), truth.cbf, truth.transit_s, labelling,
        blood[maps.field_t], control=protocol.asl == "control",
    )  # fmt: skip


def path_of(motion: Any, excitations_s: Any) -> Any:
    """The poses of a ``scanner_errors.Motion``, one per excitation, as a way between them."""
    return _library("spin_physics", "MotionPath").MotionPath(
        tuple(map(float, excitations_s)), np.asarray(motion.translation_mm), np.asarray(motion.rotation_deg)
    )  # fmt: skip


def history_of(row: Any) -> Any:
    return _library("spin_physics", "FlowHistory").FlowHistory(
        bins=row.bins, velocities=row.velocities, reach_ms=row.reach_ms
    )


def physics(**parts: Any) -> Any:
    return _library("spin_physics", "SpinPhysics").SpinPhysics(**parts)
