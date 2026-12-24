"""The lazy-encode dataset wrapper of the data pipeline director."""

from __future__ import annotations

import logging

from spectramr.infrastructure.builders.directors.wrapper_flags import optional_wrappers_declared

logger = logging.getLogger(__name__)


def wrap_lazy_encode(train_ds, val_ds, data_config, plan):
    """Both built splits in :class:`LazyEncodeWrapper` when ``data.latent_diffusion`` is enabled.

    An unbuilt split (None) gets no wrapper, so no encoder is loaded for it; val uses the same
    encoder as train for parity. ``plan`` (a LoaderPlan) supplies the worker counts; no device
    is passed, so the encoder runs on CPU.
    """
    if "lazy_encode" not in optional_wrappers_declared(data_config):
        return train_ds, val_ds
    from spectramr.data.builders.lazy_encode import LazyEncodeWrapper

    ld_cfg = data_config.latent_diffusion
    if train_ds is not None:
        train_ds = LazyEncodeWrapper(inner=train_ds, config=ld_cfg, num_workers=plan.train.workers)
    if val_ds is not None:
        val_ds = LazyEncodeWrapper(inner=val_ds, config=ld_cfg, num_workers=plan.val.workers)
    logger.info(
        "[DataPipelineDirector] Wrapped datasets in "
        f"LazyEncodeWrapper (stage1={ld_cfg.stage1_checkpoint}, latent_key={ld_cfg.latent_key})"
    )
    return train_ds, val_ds
