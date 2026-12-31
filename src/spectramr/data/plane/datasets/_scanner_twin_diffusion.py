"""The apparent diffusion of an anisotropic patient along the played gradient: one tensor per cell, or
crossing fibres. ``spectramr_io`` computes both. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_draw_patient import drawn_fields
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.data.plane.datasets._scanner_twin_disease import sample_patient
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_published import measured_table

__all__ = ["along_fibres", "along_tensor", "fibre_facts", "require_fibres"]


def _seed(maps: Any) -> int:
    return int(maps.record.get("patient_seed", maps.record.get("seed")))


def _each(maps: Any, change: Callable[[Any], Any], knob: str) -> Any:
    """``change`` of one slice, or of every slice of a Slab."""
    if not (layers := getattr(maps, "layers", None)):
        return change(maps)
    return part(knob, "tissue_maps", ("slab",)).slab([change(layer) for layer in layers])


def along_tensor(config: Any, maps: Any, b_tensor: Any) -> Any:
    """``maps`` whose ADC is that of the patient's tensor field under ``b_tensor``."""
    micro = part("diffusion_tensor", "tissue_micro", ("diffusion_tensor", "adc_along"))
    table = measured_table(config, "anisotropy")

    def seen(layer: Any) -> Any:
        tensor = micro.diffusion_tensor(layer, _seed(layer), anisotropy=table)
        return replace(layer, adc=micro.adc_along(tensor, b_tensor))

    return _each(maps, seen, "diffusion_tensor")


def _structure(row: Any, seed: int) -> Any:
    return part("fibres", "tissue_fibres", ("Microstructure",)).Microstructure(
        layout=row.layout, seed=seed if row.layout == "synthetic" else None,
        populations=row.populations, axon_share=row.axon_share, kurtosis=row.kurtosis,
        axon_radius_um=row.axon_radius_um, cells=row.cells, timing=row.pulses_ms,
    )  # fmt: skip


def along_fibres(config: Any, maps: Any, b: float, b_tensor: Any, axis: str) -> Any:
    """``maps`` whose ADC is the apparent one of the patient's fibres under ``b_tensor``, or for the axis
    ``trace`` that of the geometric mean of three scans, one along each axis."""
    library = part("fibres", "tissue_fibres", ("fibre_adc",))
    axes = (b * torch.eye(3)).unbind()
    weights = [torch.diag(row) for row in axes] if axis == "trace" else [b_tensor]

    def seen(layer: Any) -> Any:
        micro = _structure(config.fibres, _seed(layer))
        adc = [library.fibre_adc(layer, weight, micro).adc for weight in weights]
        return replace(layer, adc=torch.stack(adc).mean(0) if len(adc) > 1 else adc[0])

    return _each(maps, seen, "fibres")


def require_fibres(config: Any) -> None:
    """Refuse a tissue that no patient has, and values that the library does not take."""
    if config.fibres is None:
        return
    for name in config.patients:
        maps = sample_patient(config, name, drawn_fields(config)[0])
        try:
            along_fibres(config, maps, 1000.0, None, "trace")
        except ValueError as exc:
            raise ValueError(f"scanner_twin.fibres of {name}: {exc}") from exc


def fibre_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the block; empty without it."""
    if config.fibres is None:
        return {}
    values = "spectramr_io.tissue_fibres: layout, shares and kurtosis ASSUMED"
    return {"fibres": {**stated(config.fibres), "values": values}}
