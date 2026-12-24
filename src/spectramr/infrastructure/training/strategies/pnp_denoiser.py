"""Spectral-norm-constrained PnP denoiser builder, split out of ``pnp_strategy``."""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.distributed.owned_modules import sync_owned_buffers

__all__ = ["build_spectral_denoiser"]


def build_spectral_denoiser(strategy: Any) -> Any:
    """Build (once) a spectral-norm-constrained denoiser over the generator.

    Reads ``training.pnp.spectral_norm_iters`` and
    ``training.pnp.denoiser_lipschitz_constant`` (pitfall #15: every
    advertised knob is read + validated + stamped), wraps the generator in
    :class:`SpectralNormalizedDenoiser` to enforce the Lipschitz<=1
    contraction PnP/RED convergence requires, moves it to ``strategy.device``
    and stamps the resolved values into ``strategy.pnp_provenance``.

    Returns the wrapper (or ``None`` when PnP is disabled / no generator).
    The wrapper shares the generator's parameters via spectral-norm
    reparameterisation (``weight_orig`` replaces ``weight`` in-place), so it
    adds no NEW trainable parameters and needs no ``add_param_group``.
    """
    existing = getattr(strategy, "_denoiser", None)
    if existing is not None:
        return existing
    cfg = getattr(strategy, "_pnp_cfg", None)
    if cfg is None or not getattr(cfg, "enabled", False):
        return None
    env = getattr(strategy, "env", None)
    gen = getattr(env, "generator", None) if env is not None else None
    if gen is None:
        return None

    from spectramr.models.wrappers import SpectralNormalizedDenoiser

    # Validate the Lipschitz target (raise on illegal value, pitfall #9).
    lipschitz = float(getattr(cfg, "denoiser_lipschitz_constant", 1.0))
    if lipschitz <= 0.0:
        raise ValueError(f"training.pnp.denoiser_lipschitz_constant must be > 0; got {lipschitz}")
    n_iters = int(getattr(cfg, "spectral_norm_iters", 1))
    if n_iters < 1:
        raise ValueError(f"training.pnp.spectral_norm_iters must be >= 1; got {n_iters}")

    denoiser = SpectralNormalizedDenoiser(gen, n_power_iterations=n_iters)
    device = getattr(strategy, "device", None)
    if device is not None:
        denoiser = denoiser.to(device)
    if not denoiser.is_lipschitz_constrained:
        raise RuntimeError(
            "PnP requires a Lipschitz-constrained denoiser, but the "
            "generator exposed no Conv/Linear layers to spectral-normalise."
        )
    # Each rank draws its own power-iteration start vectors, and DDP broadcasts only
    # the buffers it saw at the wrap. Once equal, they stay equal: they iterate on
    # the synchronised weights.
    sync_owned_buffers(
        [b for n, b in denoiser.named_buffers() if n.endswith(("weight_u", "weight_v"))],
        owner=type(strategy).__name__,
        name="_denoiser",
        parallel=getattr(strategy.config, "parallel", None),
    )
    strategy._denoiser = denoiser
    # Stamp the resolved knobs into provenance (pitfall #15).
    strategy.pnp_provenance = {
        "spectral_norm_iters": n_iters,
        "denoiser_lipschitz_constant": lipschitz,
        "spectral_normed_layers": denoiser.normalised_layers,
        "red_weight": float(cfg.lambda_red),
    }
    log = getattr(strategy, "logging_service", None)
    if log is not None:
        # LoggingService exposes ``log_info`` (the ILoggingService API), not a
        # bare ``info`` — calling ``info`` crashed every PnP arm at setup
        # (b21_ulf_map, 2026-06-28: "'LoggingService' object has no attribute
        # 'info'" -> zero validation batches, CLAUDE.md #10).
        log.log_info(
            f"[PnP] spectral-normed denoiser built: {strategy.pnp_provenance}",
            model_type=getattr(getattr(strategy, "env", None), "model_type", ""),
        )
    return strategy._denoiser
