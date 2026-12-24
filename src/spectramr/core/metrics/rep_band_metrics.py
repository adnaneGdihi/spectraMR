"""The fifteen registered band metrics: one band of one term of :func:`band_terms`."""

from __future__ import annotations

from typing import Any

from torch import Tensor

from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.registry import register_metric
from spectramr.core.metrics.rep_bv_ops import kspace_context
from spectramr.core.metrics.rep_spectral_bands import band_terms


class _BandMetric:
    """One band of one term: ``band_terms(...)[band]``."""

    name, term, band = "", "", 0

    def __call__(
        self,
        prediction: Tensor,
        target: Tensor | None = None,
        *,
        context: MetricContext | None = None,
        **kwargs: Any,
    ) -> Tensor:
        ctx = kspace_context(self.name, context, kwargs)
        return band_terms(self.name, self.term, prediction, target, ctx)[self.band]


def _contract(needs: tuple[str, ...], direction: str) -> dict[str, Any]:
    # The context flag routes the map-free cross power through the k-space path too.
    flags = {"requires_reference": True, "requires_measurement_context": True}
    return {**flags, "needs": needs, "direction": direction}


_MSE = _DEFICIT = _contract(("coil_maps",), "lower")
_BIAS = _contract(("coil_maps", "pred_alt"), "lower")
_CROSS = _contract((), "higher")
_INPUT = _contract(("y_kspace",), "higher")


@register_metric("band_corrected_mse_low", **_MSE)
class BandCorrectedMSELow(_BandMetric):
    name, term, band = "band_corrected_mse_low", "corrected_mse", 0


@register_metric("band_corrected_mse_mid", **_MSE)
class BandCorrectedMSEMid(_BandMetric):
    name, term, band = "band_corrected_mse_mid", "corrected_mse", 1


@register_metric("band_corrected_mse_high", **_MSE)
class BandCorrectedMSEHigh(_BandMetric):
    name, term, band = "band_corrected_mse_high", "corrected_mse", 2


@register_metric("band_bias_squared_low", **_BIAS)
class BandBiasSquaredLow(_BandMetric):
    name, term, band = "band_bias_squared_low", "bias_squared", 0


@register_metric("band_bias_squared_mid", **_BIAS)
class BandBiasSquaredMid(_BandMetric):
    name, term, band = "band_bias_squared_mid", "bias_squared", 1


@register_metric("band_bias_squared_high", **_BIAS)
class BandBiasSquaredHigh(_BandMetric):
    name, term, band = "band_bias_squared_high", "bias_squared", 2


@register_metric("band_cross_power_low", **_CROSS)
class BandCrossPowerLow(_BandMetric):
    name, term, band = "band_cross_power_low", "cross_power", 0


@register_metric("band_cross_power_mid", **_CROSS)
class BandCrossPowerMid(_BandMetric):
    name, term, band = "band_cross_power_mid", "cross_power", 1


@register_metric("band_cross_power_high", **_CROSS)
class BandCrossPowerHigh(_BandMetric):
    name, term, band = "band_cross_power_high", "cross_power", 2


@register_metric("band_signal_deficit_low", **_DEFICIT)
class BandSignalDeficitLow(_BandMetric):
    name, term, band = "band_signal_deficit_low", "signal_deficit", 0


@register_metric("band_signal_deficit_mid", **_DEFICIT)
class BandSignalDeficitMid(_BandMetric):
    name, term, band = "band_signal_deficit_mid", "signal_deficit", 1


@register_metric("band_signal_deficit_high", **_DEFICIT)
class BandSignalDeficitHigh(_BandMetric):
    name, term, band = "band_signal_deficit_high", "signal_deficit", 2


@register_metric("band_input_cross_power_low", **_INPUT)
class BandInputCrossPowerLow(_BandMetric):
    name, term, band = "band_input_cross_power_low", "input_cross_power", 0


@register_metric("band_input_cross_power_mid", **_INPUT)
class BandInputCrossPowerMid(_BandMetric):
    name, term, band = "band_input_cross_power_mid", "input_cross_power", 1


@register_metric("band_input_cross_power_high", **_INPUT)
class BandInputCrossPowerHigh(_BandMetric):
    name, term, band = "band_input_cross_power_high", "input_cross_power", 2
