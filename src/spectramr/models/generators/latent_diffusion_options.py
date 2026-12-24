"""The options ``LatentDiffusionGenerator`` reads from its ``**kwargs`` or names itself.

Wrappers declare each as a parameter defaulting to ``None`` and forward only the ones set,
so the generator keeps its own defaults.
"""

LDG_OPTIONS = (
    "latent_channels",
    "base_channels",
    "timesteps",
    "beta_schedule",
    "device",
    "spatial_dims",
    "use_contrast_guidance",
    "num_contrasts",
    "contrast_embed_dim",
    "conditional_translation",
    "text_conditioning_enabled",
    "text_model_id",
    "conditioning_key",
    "vae_backbone",
    "vae_pretrained_id",
    "channel_multipliers",
    "attention_levels",
    "num_res_blocks",
    "cfg_drop_probs",
    "cfg_weights",
    "cfg_schedule",
    "acquisition_film",
    "latent_scaling_factor",
)


def parse_attention_levels(raw: object, depth: int) -> tuple[int, ...]:
    """``model_kwargs.attention_levels`` -> the latent U-Net levels that carry attention.

    Absent keeps no attention. Anything but a list of distinct ints in ``range(depth)`` raises.
    """
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not hasattr(raw, "__iter__"):
        raise ValueError(f"attention_levels must be a list of level indices; got {raw!r}.")
    levels = tuple(raw)  # type: ignore[arg-type]
    ints = all(isinstance(v, int) and not isinstance(v, bool) for v in levels)
    if not ints or len(set(levels)) != len(levels) or not all(0 <= v < depth for v in levels):
        raise ValueError(
            f"attention_levels must be distinct ints in [0, {depth}) (one per "
            f"channel_multipliers level); got {raw!r}."
        )
    return levels


def parse_num_res_blocks(raw: object) -> int:
    """``model_kwargs.num_res_blocks`` -> residual blocks per latent U-Net level (absent: 2)."""
    if raw is None:
        return 2
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(f"num_res_blocks must be a positive int; got {raw!r}.")
    return raw
