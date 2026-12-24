"""The extension's gradient-free coil-map estimators: the one place spectramr loads them."""

from __future__ import annotations

from spectramr.core.native_extension import extension_for, extension_submodule

__all__ = [
    "ESPIRiTSubspace",
    "calibrated_maps",
    "check_device_status",
    "espirit_maps",
    "espirit_maps_into",
    "power_iter_maps",
    "read_maps",
]

_SYMBOLS = (
    "csm_power_start",
    "csm_power_iter_into",
    "csm_calibrated_into",
    "csm_calibrated_methods",
    "csm_finish_into",
    "read_pt",
    "gpu_csm_power_iter",
    "gpu_csm_calibrated",
    "gpu_csm_espirit",
    "espirit_maps_into",
)


_USER = "the coil-sensitivity estimators"
# _SYMBOLS are the package-level entry points, probed on the package, not on a submodule.
_package = extension_for(_USER, _SYMBOLS)
_csm = extension_submodule(_USER, "csm")
_calibrated = extension_submodule(_USER, "csm_calibrated")
_file = extension_submodule(_USER, "csm_file")
_espirit = extension_submodule(_USER, "csm_espirit", ("ESPIRiTSubspace", "espirit_maps"))
_status = extension_submodule(_USER, "gpu_status", ("check",))


espirit_maps_into = _package.espirit_maps_into
ESPIRiTSubspace = _espirit.ESPIRiTSubspace
espirit_maps = _espirit.espirit_maps
check_device_status = _status.check
power_iter_maps = _csm.estimate_csm_power_iter
calibrated_maps = _calibrated.estimate_smaps_calibrated
read_maps = _file.read_maps
