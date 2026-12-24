"""Settings reader of FederatedDPConformalULFStrategy, moved out of the class file."""

from __future__ import annotations

import logging
from typing import Any

from spectramr.config.schemas.training.privacy import PrivacyConfig
from spectramr.domain.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


def configure_from_settings(self: Any) -> None:
    config = getattr(self, "config", None)
    priv = getattr(config, "privacy", None) if config is not None else None
    data = getattr(config, "data", None) if config is not None else None

    meta = getattr(config, "metadata", None) if config is not None else None
    fed = meta.get("federated") if isinstance(meta, dict) else getattr(meta, "federated", None)
    conf = fed.get("conformal") if isinstance(fed, dict) else getattr(fed, "conformal", None)
    if conf:
        raise ConfigurationError(
            "metadata.federated.conformal is declared, but this strategy has no run_calibration, "
            "so no conformal quantile would be computed. Remove the block or implement the "
            "calibration pass."
        )

    if priv is None:
        raise ConfigurationError(
            "FederatedDPConformalULFStrategy requires a `privacy` config "
            "block (noise_multiplier, max_grad_norm, target_delta). It is "
            "absent, so DP-SGD cannot be configured; refusing to train a "
            "DP strategy without a privacy guarantee."
        )
    # Coerce a raw mapping (e.g. a caller still passing an untyped dict)
    # into the typed, range-validated schema. A PrivacyConfig passes
    # through unchanged.
    if not isinstance(priv, PrivacyConfig):
        priv = PrivacyConfig.model_validate(priv)

    nm = priv.noise_multiplier
    mgn = priv.max_grad_norm
    delta = priv.target_delta
    # The sample rate (hence epsilon) depends on the real batch size: never guess it.
    if data is None:
        bs = 4
    else:
        loader = getattr(data, "loader", None)
        if loader is None:
            raise ConfigurationError(
                "FederatedDPConformalULFStrategy could not read "
                "`data.loader.batch_size` (got "
                f"data={type(data).__name__}). The DP sample rate is "
                "computed from it, so a substituted default would silently "
                "invalidate the reported privacy guarantee."
            )
        bs = loader.batch_size
    self._dp_batch_size = int(bs) if bs and bs >= 1 else 1

    ds = self._resolve_dataset_size(priv, data)
    sample_rate = max(min(self._dp_batch_size / ds, 1.0), 1e-4)
    self._dp_dataset_size = ds
    self._dp_sample_rate = sample_rate

    # Range checks live in configure_dp; let its ValueError propagate so an
    # invalid budget fails at construction rather than degrading to a
    # non-private run (no try/except swallow).
    self.configure_dp(
        noise_multiplier=nm,
        max_grad_norm=mgn,
        sample_rate=sample_rate,
        target_delta=delta,
    )
    self._require_per_sample_compatible_optimisation(config)

    # Stamp the resolved budget into provenance (one-time, structured).
    logger.info(
        "[FederatedDPConformalULF] DP configured from config.privacy: "
        "noise_multiplier=%.4f, max_grad_norm=%.4f, target_delta=%.2e, "
        "batch_size=%d, dataset_size=%d, sample_rate=%.6f, clipping=per_sample",
        nm,
        mgn,
        delta,
        self._dp_batch_size,
        ds,
        sample_rate,
    )
