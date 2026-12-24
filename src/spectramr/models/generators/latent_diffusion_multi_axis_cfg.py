r"""Latent diffusion with multi-axis classifier-free guidance declared as axis lists.

``latent_diffusion_multi_axis_cfg`` is :class:`LatentDiffusionGenerator` with the
CFG knobs spelled as parallel lists::

    cfg_axes:       [condition, contrast]
    cfg_weights:    [4.0, 1.5]
    cfg_drop_probs: [0.1, 0.1]      # or a mapping axis -> p
    cfg_schedule:   {condition: {type: linear, start: 6.0, end: 1.0}}

The lists are translated into the generator's mapping form, so the one owner of
axis validation, training dropout and guided sampling stays
:func:`~spectramr.models.generators.latent_cfg.resolve_latent_cfg`. An axis outside
the latent path's set (``condition``, ``contrast``) raises there, as does an axis
with no data in the batch (``pathology``, ``thickness``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from spectramr.models.generators.latent_diffusion_generator import LatentDiffusionGenerator
from spectramr.models.generators.latent_diffusion_options import LDG_OPTIONS
from spectramr.models.registry import register_model

__all__ = ["LatentDiffusionMultiAxisCFG", "translate_axis_lists"]


def _as_list(name: str, value: object) -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a list; got {value!r}.")
    return list(value)


def translate_axis_lists(
    cfg_axes: object,
    cfg_weights: object,
    cfg_drop_probs: object = None,
) -> tuple[dict[str, float] | None, dict[str, float]]:
    """Turn ``cfg_axes`` + list ``cfg_weights`` (+ ``cfg_drop_probs``) into mappings.

    Returns ``(drop_probs, weights)``; ``drop_probs`` is ``None`` when undeclared so
    the generator's own default applies. Shape errors raise; axis legality is
    checked downstream by ``resolve_latent_cfg``.
    """
    axes = [str(a) for a in _as_list("cfg_axes", cfg_axes)]
    if not axes:
        raise ValueError("cfg_axes must name at least one axis.")
    if len(set(axes)) != len(axes):
        raise ValueError(f"cfg_axes repeats an axis: {axes}.")
    weights = _as_list("cfg_weights", cfg_weights)
    if len(weights) != len(axes):
        raise ValueError(
            f"cfg_weights has {len(weights)} entries but cfg_axes names {len(axes)}: "
            "the lists are parallel, one weight per axis."
        )
    weight_map = {axis: float(w) for axis, w in zip(axes, weights, strict=True)}
    if cfg_drop_probs is None:
        return None, weight_map
    if isinstance(cfg_drop_probs, Mapping):
        unknown = sorted(set(map(str, cfg_drop_probs)) - set(axes))
        if unknown:
            raise ValueError(f"cfg_drop_probs names axes outside cfg_axes: {unknown}.")
        return {str(a): float(p) for a, p in cfg_drop_probs.items()}, weight_map
    drops = _as_list("cfg_drop_probs", cfg_drop_probs)
    if len(drops) != len(axes):
        raise ValueError(f"cfg_drop_probs has {len(drops)} entries but cfg_axes names {len(axes)}.")
    return {axis: float(p) for axis, p in zip(axes, drops, strict=True)}, weight_map


# Capabilities mirror ``latent_diffusion`` exactly (test_registry_capability_parity.py).
@register_model(
    name="latent_diffusion_multi_axis_cfg",
    training_mode="diffusion",
    supports_contrast_conditioning=True,
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    requires_paired_data=True,
)
class LatentDiffusionMultiAxisCFG(LatentDiffusionGenerator):
    """Latent diffusion whose CFG axes, weights and schedule are declared as lists."""

    def __init__(
        self,
        config: Any = None,
        in_channels: int | None = None,
        out_channels: int | None = None,
        cfg_axes: object = None,
        cfg_weights: object = None,
        cfg_drop_probs: object = None,
        vae_checkpoint_path: str | None = None,
        freeze_vae: bool = True,
        latent_channels: Any = None,
        base_channels: Any = None,
        timesteps: Any = None,
        beta_schedule: Any = None,
        device: Any = None,
        spatial_dims: Any = None,
        use_contrast_guidance: Any = None,
        num_contrasts: Any = None,
        contrast_embed_dim: Any = None,
        conditional_translation: Any = None,
        text_conditioning_enabled: Any = None,
        text_model_id: Any = None,
        conditioning_key: Any = None,
        vae_backbone: Any = None,
        vae_pretrained_id: Any = None,
        channel_multipliers: Any = None,
        attention_levels: Any = None,
        num_res_blocks: Any = None,
        cfg_schedule: Any = None,
        acquisition_film: Any = None,
        latent_scaling_factor: Any = None,
    ) -> None:
        if cfg_axes is None or cfg_weights is None:
            raise ValueError(
                "latent_diffusion_multi_axis_cfg needs cfg_axes and cfg_weights (parallel "
                "lists); without them it is plain latent_diffusion."
            )
        drops, weights = translate_axis_lists(cfg_axes, cfg_weights, cfg_drop_probs)
        local = locals()
        options = {k: local[k] for k in LDG_OPTIONS if local[k] is not None}
        options["cfg_weights"] = weights
        if drops is not None:
            options["cfg_drop_probs"] = drops
        else:
            options.pop("cfg_drop_probs", None)
        super().__init__(
            config=config,
            in_channels=in_channels,
            out_channels=out_channels,
            vae_checkpoint_path=vae_checkpoint_path,
            freeze_vae=freeze_vae,
            **options,
        )
