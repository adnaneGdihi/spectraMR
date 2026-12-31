"""Which arguments of a generator are defaulted or dropped before its constructor sees them."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from torch import nn

__all__ = ["map_generator_params"]

_DIFFUSION_UNET_FILTER = {
    "acceleration_config",
    "features",
    "time_dim",
    "hidden_dims",
    "num_resblocks",
    "param_group",
}


def _diffusion_unet_defaults() -> dict[str, Any]:
    return {
        "model_channels": 128,
        "channel_mult": (1, 2, 4, 8),
        "use_dense_skip": True,
        "dropout": 0.1,
        "output_activation": nn.Tanh(),
    }


#: The diffusion-denoiser UNet is the configurable UNet with these options on.
_DEFAULTS: dict[str, Callable[[], dict[str, Any]]] = {
    "enhanced_deep_unet": _diffusion_unet_defaults
}

#: ``model_type -> arguments removed before construction``.
_DROPPED: dict[str, set[str]] = {
    "diffusion_sr": {
        "acceleration_config",
        "use_mc_dropout",
        "mc_dropout_p",
        "num_res_blocks",
        "attention_resolutions",
        "xdiffusion_latent_bridge",
        "latent_context_dim",
        "cross_domain_encoder",
        "chi_square_guidance",
        "num_heads",
        "input_type",
        "latent_dim",
        "image_size",
        "features",
        "feature_dim",
        "num_layers",
        "use_attention",
        "straight_path",
    },
    "rectified_flow": {
        "acceleration_config",
        "feature_dim",
        "num_layers",
        "use_attention",
        "straight_path",
    },
    "unetr_generator": {"features", "acceleration_config"},
    "laplace_diffusion_generator": {"features", "acceleration_config"},
    "laplace_diffusion": {"features", "acceleration_config"},
    "rician_diffusion_generator": {"features", "acceleration_config"},
    "rician_diffusion": {"features", "acceleration_config"},
    "stable_diffusion_adapter": {"acceleration_config"},
    "score_based_diffusion": {
        "acceleration_config",
        "features",
        "score_matching",
    },
    "score_based_diffusion_generator": {
        "acceleration_config",
        "features",
        "score_matching",
    },
    "neural_ode": {
        "acceleration_config",
        "ode_solver",
        "latent_dim",
        "hidden_dim",
    },  # Filter hidden_dim if present
    "neural_ode_adaptive": {
        "hidden_dim",
        "in_channels",
        "out_channels",
        "acceleration_config",
    },
    "enhanced_unet": {
        "acceleration_config",
        "hidden_dim",
        "out_channels",
        "features",
        "num_layers",
        "solver",
        "rtol",
        "atol",
        "adaptive",
    },
    "enhanced_deep_unet": _DIFFUSION_UNET_FILTER,
    "vit_kan": {
        "acceleration_config",
        "num_classes",
        "dropout_prob",
        "attention_dropout_prob",
        "use_cls_token",
        "use_mean_pooling",
        "use_stochastic_depth",
        "stochastic_depth_prob",
        "num_res_blocks",
        "use_mc_dropout",
        "mc_dropout_p",
        "attention_resolutions",
        "xdiffusion_latent_bridge",
        "latent_context_dim",
        "cross_domain_encoder",
        "chi_square_guidance",
    },
    "pin_nerf": {
        "acceleration_config",
        "norm_type",
        "act_type",
        "dropout_p",
        "use_mc_dropout",
        "mc_dropout_p",
        "cold_schedule",
        "config",
        "pos_enc_levels",
        "features",
        "in_channels",
        "out_channels",
        "hidden_dim",
        "num_layers",
        "activation_type",
    },
    "fno": {
        "acceleration_config",
        "norm_type",
        "act_type",
        "dropout_p",
    },
    "graph_unet": {
        "acceleration_config",
        "num_layers",
        "use_mc_dropout",
        "mc_dropout_p",
        "cold_schedule",
        "config",
    },
    "medgs": {
        "acceleration_config",
        "output_type",
        "in_channels",
        "out_channels",
        "embed_dim",
        "input_ch",
        "output_ch",
    },
    "physics_aware_gaussian_splatter": {
        "acceleration_config",
        "output_type",
        "in_channels",
        "out_channels",
        "embed_dim",
        "input_ch",
        "output_ch",
    },
}


def map_generator_params(model_type: str, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """``kwargs`` with ``model_type``'s defaults filled in and its dropped arguments removed."""
    defaults = _DEFAULTS.get(model_type, dict)()
    dropped = _DROPPED.get(model_type, set())
    return {k: v for k, v in {**defaults, **kwargs}.items() if k not in dropped}
