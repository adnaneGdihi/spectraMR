"""The extension's scan noise-covariance fit and its store: the one place spectramr loads it."""

from __future__ import annotations

import importlib

from spectramr.core.native_extension import extension_for, extension_submodule

__all__ = [
    "CovarianceSettingsMismatch",
    "NonBandSupportError",
    "UnidentifiableCovarianceError",
    "noise_fit",
]

_SYMBOLS = (
    "noise_fit_cpu",
    "gpu_noise_fit",
    "read_noise_covariances",
    "write_noise_covariances",
    "CovarianceSettingsMismatch",
)


extension_for("the scan noise-covariance fit", _SYMBOLS)
noise_fit = extension_submodule("the scan noise-covariance fit", "noise_fit")
NonBandSupportError = noise_fit.NonBandSupportError
UnidentifiableCovarianceError = noise_fit.UnidentifiableCovarianceError
# The store's exception lives on the package, not on the submodule; the probe above covered it.
CovarianceSettingsMismatch = importlib.import_module(noise_fit.__package__).CovarianceSettingsMismatch
