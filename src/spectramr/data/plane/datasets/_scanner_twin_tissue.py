"""The patient as one protocol sees it beyond T1, T2, PD and ADC: contrast agent, labelled blood,
diffusion along the played gradient and perfusion. ``spectramr_io`` computes each; input and target
are scanned from the same maps. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.data.plane.datasets._scanner_twin_diffusion import along_fibres, along_tensor
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_published import measured_table

__all__ = ["adc_quantity", "tissue_prepared"]


def adc_quantity(config: Any) -> str | None:
    """What the ADC target map holds where it is not the scanners' one isotropic value."""
    spin = config.spin_physics
    if config.diffusion_tensor or config.fibres is not None or (spin is not None and spin.mean_diffusivity):
        return "mean_diffusivity"
    perfused = spin is not None and spin.pools is not None and spin.pools.kind == "perfused"
    return "tissue_diffusivity_without_ivim" if config.ivim is not None or perfused else None


def _weighting(scanner: Any, anatomy: str, protocol: str, slice_mm: float) -> tuple[float, Any]:
    """``(b, b_tensor)`` of the readout at the k-space centre of the protocol's own sequence."""
    kept = scanner.__dict__.setdefault("weightings", {})
    key = (anatomy, protocol, slice_mm)
    if key not in kept:
        events = scanner.full_sequence(anatomy, protocol, slice_mm)[1].timeline()
        central = min(events, key=lambda e: float((e.k[:, :2] ** 2).sum(1).min()))
        kept[key] = (float(central.b), central.b_tensor)
    return kept[key]


def tissue_prepared(scanner: Any, anatomy: str, protocol: str, maps: Any) -> Any:
    """``maps`` as ``protocol`` sees them; the same object when no tissue option applies to it. An
    anatomy without a sourced ADC is only scanned without diffusion weighting."""
    config = scanner.config
    row = config.protocols[protocol]
    if row.contrast_minutes is not None:
        micro = part("protocols.*.contrast_minutes", "tissue_micro", ("uptake",))
        maps = micro.uptake(
            maps, row.contrast_minutes, row.contrast_dose_mmol_kg,
            permeability=measured_table(config, "permeability"),
        )  # fmt: skip
    arrives = config.spin_physics is not None and config.spin_physics.labelled_blood is not None
    if row.asl is not None and not arrives:
        flow = part("protocols.*.asl", "tissue_flow", ("asl_pair",))
        pair = flow.asl_pair(
            maps, label_s=row.asl_label_s, delay_s=row.asl_delay_s,
            cbf=measured_table(config, "cerebral_blood_flow"),
        )  # fmt: skip
        maps = pair[("control", "label").index(row.asl)]
    if not (config.diffusion_tensor or config.fibres or config.ivim) or not maps.adc_known:
        return maps
    b, b_tensor = _weighting(scanner, anatomy, protocol, maps.slice_mm)
    if b <= 0:
        return maps
    if config.diffusion_tensor and row.b_axis != "trace":
        maps = along_tensor(config, maps, b_tensor)
    if config.fibres is not None:
        maps = along_fibres(config, maps, b, b_tensor, row.b_axis)
    if config.ivim is not None:
        flow = part("ivim", "tissue_flow", ("ivim_adc",))
        own = config.ivim.fraction
        maps = flow.ivim_adc(
            maps, b, d_star=config.ivim.d_star,
            fraction=measured_table(config, "perfusion") if own is None else own,
        )  # fmt: skip
    return maps
