"""The flat ``model_kwargs`` keys each migrated backbone family moved into its ``backbone`` node.

Frozen data, in the config layer so the relocation records (infrastructure), the migrator and the
generator's refusal of a flat knob (models) all read one map.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "DEAD_PREFIX",
    "FAMILY_MOVES",
    "foreign_family_knobs",
    "legacy_knobs",
]

#: ``(backbone_type values) -> {flat key: new path under model.model_kwargs}``.
FAMILY_MOVES: dict[tuple[str, ...], dict[str, str]] = {
    ("dit", "uvit", "diffit"): {
        "backbone_type": "backbone.type",
        "depth": "backbone.params.num_layers",
        "heads": "backbone.params.num_heads",
        "patch_size": "backbone.params.patch_size",
        "mlp_ratio": "backbone.params.mlp_ratio",
        "max_timesteps": "backbone.params.max_timesteps",
        "token_stem": "backbone.params.token_stem",
        "token_tail": "backbone.params.token_tail",
        "token_grid": "backbone.params.token_grid",
        "token_positions": "backbone.params.token_positions",
    },
    ("kspace_former",): {
        "backbone_type": "backbone.type",
        "depth": "backbone.params.num_layers",
        "heads": "backbone.params.num_heads",
        "patch_size": "backbone.params.patch_size",
        "mlp_ratio": "backbone.params.mlp_ratio",
        "stem_channels": "backbone.params.stem_channels",
        "max_timesteps": "backbone.params.max_timesteps",
    },
    ("kspace_ar", "kspace_masked"): {
        "backbone_type": "backbone.type",
        "depth": "backbone.params.num_layers",
        "heads": "backbone.params.num_heads",
        "mlp_ratio": "backbone.params.mlp_ratio",
        "max_timesteps": "backbone.params.max_timesteps",
        "token_positions": "backbone.params.token_positions",
        # The axis is the acquisition's: the key left the backbone's params for its one owner.
        "line_axis": "data.acquisition.phase_encode_axis",
    },
    ("vision_transformer",): {
        "backbone_type": "backbone.type",
        "patch_size": "backbone.params.patch_size",
        "num_heads": "backbone.params.num_heads",
        "mlp_ratio": "backbone.params.mlp_ratio",
        "use_conv_stem": "backbone.params.use_conv_stem",
    },
    ("swin_transformer",): {
        "backbone_type": "backbone.type",
        "depths": "backbone.params.depths",
        "num_heads": "backbone.params.num_heads",
        "window_size": "backbone.params.window_size",
        "patch_size": "backbone.params.patch_size",
        "mlp_ratio": "backbone.params.mlp_ratio",
        "qkv_bias": "backbone.params.qkv_bias",
        "drop_rate": "backbone.params.dropout",
        "attn_drop_rate": "backbone.params.attn_drop_rate",
    },
    ("swinir",): {
        "backbone_type": "backbone.type",
        "depths": "backbone.params.depths",
        "num_heads": "backbone.params.num_heads",
        "window_size": "backbone.params.window_size",
        "patch_size": "backbone.params.patch_size",
        "mlp_ratio": "backbone.params.mlp_ratio",
        "qkv_bias": "backbone.params.qkv_bias",
        "qk_scale": "backbone.params.qk_scale",
        "drop_rate": "backbone.params.dropout",
        "attn_drop_rate": "backbone.params.attn_drop_rate",
        "drop_path_rate": "backbone.params.drop_path_rate",
        "patch_norm": "backbone.params.patch_norm",
        "upscale": "backbone.params.upscale",
        "global_residual": "backbone.params.global_residual",
    },
    ("restormer",): {
        "backbone_type": "backbone.type",
        "num_blocks": "backbone.params.num_blocks",
        "num_refinement_blocks": "backbone.params.num_refinement_blocks",
        "heads": "backbone.params.num_heads",
        "ffn_expansion_factor": "backbone.params.ffn_expansion_factor",
        "bias": "backbone.params.bias",
        "scale": "backbone.params.scale",
    },
    ("complex_unet", "unet"): {
        "backbone_type": "backbone.type",
        "padding_mode": "backbone.params.padding_mode",
        "phase_safe_dim": "backbone.params.phase_safe_dim",
    },
    ("swin_diff_rec",): {
        "backbone_type": "backbone.type",
        "channel_mults": "backbone.params.channel_mults",
        "swin_depth": "backbone.params.swin_depth",
        "swin_heads": "backbone.params.num_heads",
        "swin_window_size": "backbone.params.window_size",
        "physics_emb_dim": "backbone.params.physics_emb_dim",
    },
    ("swin_diff_rec_kan",): {
        "backbone_type": "backbone.type",
        "channel_mults": "backbone.params.channel_mults",
        "swin_depth": "backbone.params.swin_depth",
        "swin_heads": "backbone.params.num_heads",
        "swin_window_size": "backbone.params.window_size",
        "physics_emb_dim": "backbone.params.physics_emb_dim",
        "kan_type": "backbone.params.kan_type",
        "kan_num_grids": "backbone.params.kan_num_grids",
    },
    ("nafnet",): {
        "backbone_type": "backbone.type",
        "enc_blk_nums": "backbone.params.enc_blk_nums",
        "middle_blk_num": "backbone.params.middle_blk_num",
        "dec_blk_nums": "backbone.params.dec_blk_nums",
        "global_residual": "backbone.params.global_residual",
    },
    ("vision_mamba",): {
        "backbone_type": "backbone.type",
        "mamba_hidden_dim": "backbone.params.hidden_dim",
        "mamba_config": "backbone.params.mamba_config",
        "spatial_dims": "backbone.params.spatial_dims",
        # MambaUNet never took a depth: the builder popped the key unread.
        "mamba_depth": "dead:the Mamba U-Net has no depth parameter; the key was popped unread",
    },
    ("sense_combined_unet",): {"backbone_type": "backbone.type"},
    ("reference_guided_unet",): {
        "backbone_type": "backbone.type",
        "levels": "backbone.params.depth",
        "heads": "backbone.params.num_heads",
        "max_timesteps": "backbone.params.max_timesteps",
    },
    ("e2e_varnet",): {
        "backbone_type": "backbone.type",
        "e2e_varnet_num_cascades": "backbone.params.num_cascades",
        "e2e_varnet_chans": "backbone.params.base_channels",
        "e2e_varnet_pools": "backbone.params.depth",
        "e2e_varnet_sens_maps": "backbone.params.sens_maps",
        "e2e_varnet_sens_chans": "backbone.params.sens_base_channels",
        "e2e_varnet_sens_pools": "backbone.params.sens_depth",
    },
    ("modl",): {
        "backbone_type": "backbone.type",
        "modl_num_unrolls": "backbone.params.num_cascades",
        "modl_cg_iterations": "backbone.params.num_cg_iterations",
        "modl_features": "backbone.params.base_channels",
        "modl_layers": "backbone.params.num_layers",
        "modl_lambda_init": "backbone.params.lambda_init",
    },
    ("classical_sense",): {
        "backbone_type": "backbone.type",
        "classical_regularization": "backbone.params.regularization",
        "classical_lambda": "backbone.params.regularization_weight",
        "classical_num_iterations": "backbone.params.num_iterations",
        "classical_step_size": "backbone.params.step_size",
        "classical_wavelet": "backbone.params.wavelet",
        "classical_levels": "backbone.params.num_wavelet_levels",
    },
    ("diff_varnet",): {
        "backbone_type": "backbone.type",
        "num_unrolls": "backbone.params.num_cascades",
        "physics_emb_dim": "backbone.params.physics_emb_dim",
    },
    ("diff_varnet_kan",): {
        "backbone_type": "backbone.type",
        "num_unrolls": "backbone.params.num_cascades",
        "physics_emb_dim": "backbone.params.physics_emb_dim",
        "kan_type": "backbone.params.kan_type",
        "kan_num_grids": "backbone.params.kan_num_grids",
    },
    ("score_mri",): {
        "backbone_type": "backbone.type",
        "score_mri_sigma_min": "backbone.params.sigma_min",
        "score_mri_sigma_max": "backbone.params.sigma_max",
        "score_mri_num_steps": "backbone.params.num_steps",
        "score_mri_snr": "backbone.params.snr",
        "score_mri_corrector_steps": "backbone.params.corrector_steps",
        "score_mri_seed": "backbone.params.seed",
        "score_mri_channel_mult": "backbone.params.channel_mult",
        # One owner: the backbone reads the physics weight, so the knob left.
        "score_mri_dc_weight": "physics.data_consistency.weight",
    },
    ("hat",): {
        "backbone_type": "backbone.type",
        "depth": "backbone.params.num_layers",
        "heads": "backbone.params.num_heads",
        "window_size": "backbone.params.window_size",
        "cab_weight": "backbone.params.cab_weight",
        "max_timesteps": "backbone.params.max_timesteps",
    },
}


DEAD_PREFIX = "dead:"


def foreign_family_knobs(
    backbone_type: str, model_kwargs: Mapping[str, Any]
) -> list[tuple[tuple[str, ...], list[str]]]:
    """``(owning backbone_type values, declared flat keys)`` of each other family's prefixed knobs."""
    out = []
    for names, moves in FAMILY_MOVES.items():
        if backbone_type in names:
            continue
        prefixes = tuple(f"{n}_" for n in names)
        keys = sorted(k for k in moves if k.startswith(prefixes) and k in model_kwargs)
        if keys:
            out.append((names, keys))
    return out


def legacy_knobs(model_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """A declared backbone node's params under their flat spellings; empty without a node.

    The unrolled and solver backbones keep their knob rules in one place, keyed by the old
    ``e2e_varnet_*`` / ``modl_*`` / ``classical_*`` names; this view feeds those rules the
    node's params, so a rule and its message have one owner.
    """
    node = model_kwargs.get("backbone")
    if not (isinstance(node, Mapping) and "type" in node):
        return {}
    params = node.get("params") or {}
    for names, moves in FAMILY_MOVES.items():
        if node["type"] in names:
            prefix = "backbone.params."
            return {
                key: params[path.removeprefix(prefix)]
                for key, path in moves.items()
                if path.startswith(prefix) and params.get(path.removeprefix(prefix)) is not None
            }
    return {}
