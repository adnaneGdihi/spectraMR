"""The maps ``data.quantitative`` can name."""

from typing import Literal

__all__ = ["QuantitativeInputMap", "QuantitativeMap"]

QuantitativeMap = Literal[
    "t1",
    "t2",
    "t2star",
    "r2star",
    "pd",
    "adc",
    "fa_dti",
    "chi",
    "b1",
    "cbf",
    "att",
    "mtr",
    "mtsat",
    "r1",
    "shift",
    "mtr_asym",
    "amide",
    "noe",
    "temperature",
]
#: Maps a fit reads beside its images, one value per voxel.
QuantitativeInputMap = Literal["b1", "t1", "m0", "shift", "drift_reference"]
