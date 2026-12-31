"""A model chosen by ``val_mass_conservation`` and the vessel whose balance that metric scores."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_vessel_physics import loses_blood

__all__ = ["refuse_unbalanced_vessel"]

_METRIC = "val_mass_conservation"
#: The vessel of a healthy slab that is measured where it is not the aorta.
_MEASURED = {"brain": "sagittal_sinus"}
#: Blocks of ``phase_contrast`` that put something else in the place of the vessels of a slab.
_BLOCKS = {"csf": "CSF", "flow_field": "flow_field"}


def refuse_unbalanced_vessel(settings: Any) -> None:
    """Raise when the best model is chosen by the balance of a vessel whose true flow is not balanced.

    Its items have no ``outlet_mask``, so the metric would never be reported.
    """
    twin = getattr(settings.data, "scanner_twin", None)
    row = getattr(twin, "phase_contrast", None)
    slab = row is not None and row.volume is not None
    own = [n for n, title in _BLOCKS.items() if slab and getattr(row, n) is not None]
    named = str(settings.metrics.best_metric_name)
    if row is None or twin.item != "phase_contrast" or not named.startswith(_METRIC):
        return
    for anatomy in sorted({name.split("/")[0] for name in twin.patients}):
        vessel = _BLOCKS[own[0]] if own else _MEASURED.get(anatomy, "aorta")
        if why := loses_blood(row, anatomy, vessel):
            block = own[0] if own else "vessel_physics"
            raise ValueError(
                f"metrics.best_metric_name: {named} is not defined for the {vessel} of data.scanner_twin: "
                f"{why} (phase_contrast.{block}); use val_velocity_rmse_roi"
            )
