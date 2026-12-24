"""Config -> generator kwarg injections for ``training.diffusion`` (steps 3a-bis to 3a-quater)."""

from __future__ import annotations

from typing import Any


def inject_diffusion_kwargs(
    config: Any, kwargs: dict[str, Any], contract: Any, owners: dict[str, str]
) -> None:
    """Forward the declared ``training.diffusion`` sampler, horizon and reverse budget."""
    # 3a-bis. training.diffusion.sampler, only when the arm declared it: the schema
    #     default names no sampler every generator registers (#2445). The consumer
    #     validates it, since a model whose reverse loop never looks it up must not be refused.
    _diffusion = getattr(getattr(config, "training", None), "diffusion", None)
    _declared_sampler = (
        _diffusion.sampler
        if _diffusion and "sampler" in getattr(_diffusion, "model_fields_set", ())
        else None
    )
    if (
        _declared_sampler
        and "sampler" not in kwargs
        and ("sampler" in contract.accepted or contract.accepts_var_kwargs)
    ):
        kwargs["sampler"] = str(_declared_sampler)

    # A generator that names ``inference_sampler`` would otherwise fall back to its own default.
    _posterior = getattr(_diffusion, "inference_sampler", None) if _diffusion else None
    if _posterior and "inference_sampler" in contract.accepted:
        kwargs["inference_sampler"] = str(_posterior)
        owners["inference_sampler"] = "training.diffusion.inference_sampler"

    # 3a-ter. training.diffusion.timesteps is the horizon the strategy samples t
    #     from, so a generator that names ``num_timesteps`` takes its mask ladder
    #     and time embedding from it; a model_kwargs copy is claimed (and refused).
    _horizon = getattr(_diffusion, "timesteps", None) if _diffusion else None
    if isinstance(_horizon, int) and "num_timesteps" in contract.accepted:
        if "timesteps" not in contract.accepted:
            kwargs.pop("timesteps", None)
        kwargs["num_timesteps"] = _horizon
        owners["num_timesteps"] = owners["timesteps"] = "training.diffusion.timesteps"

    # 3a-quater. training.diffusion.sampling_steps is the reverse budget validation resolves,
    #     so a generator that names ``sampling_steps`` takes it (#566).
    _steps = getattr(_diffusion, "sampling_steps", None) if _diffusion else None
    if isinstance(_steps, int) and "sampling_steps" in contract.accepted:
        kwargs["sampling_steps"] = _steps
        owners["sampling_steps"] = "training.diffusion.sampling_steps"
