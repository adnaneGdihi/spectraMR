"""The one table of the ``model.model_kwargs`` keys that left the namespace (Article 8.3).

A record is global (every model_type), except a ``"renamed"`` or ``"child"`` one, which is
scoped to the model_types whose constructor renamed the parameter or moved it into a child
node: the same legacy spelling stays valid for any other model. A ``"moved"`` record is scoped
when another model's constructor declares the same name. A ``"child"`` record fans one
legacy key out to several targets. The scopes are checked against the model registry on first
lookup, and an unknown model_type raises (rule 3).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from typing import Any

from spectramr.infrastructure.builders.kwarg_renames import RENAME_ENTRIES
from spectramr.infrastructure.builders.model_kwarg_child_records import CHILD_ENTRIES, KERNEL
from spectramr.infrastructure.builders.model_kwarg_family_records import family_entries
from spectramr.infrastructure.builders.model_kwarg_relocation_record import (
    REST_KEY,
    Relocation,
    binds,
    targets,
)

__all__ = [
    "MODEL_KWARG_RELOCATIONS",
    "Relocation",
    "record_for",
    "relocation_for",
    "targets",
    "validate_relocation_scopes",
]


def _copy(canonical: str, reason: str) -> Relocation:
    return Relocation(canonical, "ssot-copy", "2026-11-23", reason)


def _moved(
    canonical: str, since: str, reason: str, models: tuple[str, ...] = ()
) -> Relocation:
    return Relocation(canonical, "moved", since, reason, models)


_CHILD_TARGET = re.compile(r"\w+(\.(type|params\.(\w+|\*|\{key\})))?")

_DIFFUSION = "the strategy samples t from it"
_DC = "the DC layer is configured from physics.data_consistency"
_CHANNELS = "the factory passes model.in_channels/out_channels itself"
_RATIO = "the optimizer owns the category ratios (Article 8.3 K1)"
_WARM = "ModelBuilder loads the warm start (Article 8.3 W1)"
_QMAP = "CalibratedQMapStrategy reads the gain model (Article 8.3 Q1)"
_QMAP_PATH = "training.calibrated_qmap"
_DIS = "DisentangledTrainingStrategy reads it (Article 8.3)"
_DIFF = "DisentangledDiffusionStrategy reads it (Article 8.3)"
_GUIDED = "GuidedSuperResolutionStrategy reads it (Article 8.3)"
_KAN = "optimization.optimizer.category_groups.kan_spline"


def _renamed(canonical: str, models: tuple[str, ...], since: str, reason: str) -> Relocation:
    return Relocation(canonical, "renamed", since, reason, models)


def _unbuilt(canonical: str, models: tuple[str, ...], since: str, reason: str) -> Relocation:
    return Relocation(canonical, "unbuilt", since, reason, models)


_UNET_TYPES = ("configurable_unet", "standard_unet", "enhanced_deep_unet", "enhanced_unet")
_UNET_NO_LAYER = (
    "this UNet has one block per level, takes its attention from attention_type/use_attention "
    "and its widths from features/base_channels"
)
_UNET_NO_LATENT = "a U-Net has no latent; its width comes from features/base_channels"

#: ``{legacy model_kwargs key: Relocation}``; one record per legacy spelling.
_ENTRIES: dict[str, Relocation | tuple[Relocation, ...]] = {
    **CHILD_ENTRIES,
    **family_entries(),
    "mean_checkpoint": _moved(
        "model.warm_start.mean_checkpoint",
        "2026-11-23",
        "the strategy loads the trained mean the directions describe (warm start)",
    ),
    "window": _renamed(
        "window_size", KERNEL, "2026-11-23", "the standard spatial-extent name"
    ),
    "num_contrasts": _copy("data.multi_contrast.n_contrasts", "it sizes the contrast embedding"),
    "timesteps": _copy("training.diffusion.timesteps", _DIFFUSION),
    "num_timesteps": _copy("training.diffusion.timesteps", _DIFFUSION),
    "sampling_steps": _copy("training.diffusion.sampling_steps", "validation samples with it"),
    "dc_method": _copy("physics.data_consistency.method", _DC),
    "dc_weight": _copy("physics.data_consistency.weight", _DC),
    "use_dc": _copy("physics.data_consistency.enabled", _DC),
    "in_channels": _copy("model.in_channels", _CHANNELS),
    "out_channels": _copy("model.out_channels", _CHANNELS),
    "kan_lr_ratio": _moved(f"{_KAN}.lr_multiplier", "2026-11-22", _RATIO),
    "kan_weight_decay_ratio": _moved(f"{_KAN}.weight_decay_multiplier", "2026-11-22", _RATIO),
    "attention_gamma_lr_ratio": _moved(
        "optimization.optimizer.category_groups.attention_gamma.lr_multiplier", "2026-11-22", _RATIO
    ),
    "vae_checkpoint_path": _moved("model.warm_start.vae_checkpoint_path", "2026-11-23", _WARM),
    "freeze_vae": _moved("model.warm_start.freeze_vae", "2026-11-23", _WARM),
    "backbone_checkpoint": _moved("model.warm_start.backbone_checkpoint", "2026-11-23", _WARM),
    **{
        key: _moved(f"{_QMAP_PATH}.{key}", "2026-11-23", _QMAP)
        for key in ("gain_mode", "contrast_dropout", "gain_ratio_prior", "series_gain")
    },
    **{
        key: _moved(f"training.disentangled.{key}", "2026-11-23", _DIS, ("disentangled_mri",))
        for key in (
            "bloch_protocol_by_contrast",
            "bloch_sequence_by_contrast",
            "dipole_pad_z",
            "enable_pcgrad",
            "learnable_flip_angle",
            "fno_epg_weights",
        )
    },
    "use_fno_epg": _moved(
        "training.disentangled.enable_fno_epg", "2026-12-01", _DIS, ("disentangled_mri",)
    ),
    **{
        key: _moved(
            f"training.disentangled_diffusion.{key}", "2026-11-23", _DIFF, ("tissue_diffusion_mri",)
        )
        for key in ("lambda_bloch_dc", "lambda_noise")
    },
    **{
        key: _moved(f"training.guided_sr.{key}", "2026-11-23", _GUIDED, ("disentangled_mri",))
        for key in (
            "lambda_adv",
            "lambda_content_preservation",
            "lambda_recon",
            "lambda_ref_consistency",
            "reference_mode",
            "reference_slab_size",
        )
    },
    "n_layers": _renamed(
        "num_layers",
        ("cs_mno_operator", "hs_mno_operator", "c_mno_operator", "s_mno_operator", "me_mno_operator"),
        "2026-11-23",
        "standard name for a stacked-layer count",
    ),
    "hiddein_channels": _renamed(
        "hidden_channels",
        ("domain_discriminator", "vqgan_generator"),
        "2026-11-23",
        "typo fixed in the constructor",
    ),
    "base_dim": _renamed(
        "base_channels", ("tissue_diffusion_mri",), "2026-11-23", "the standard base-width name"
    ),
    "n_steps": _renamed(
        "num_timesteps", ("tissue_diffusion_mri",), "2026-11-23", "the standard timestep-count name"
    ),
    **{
        key: _unbuilt("features", _UNET_TYPES, "2026-11-23", _UNET_NO_LAYER)
        for key in (
            "num_res_blocks",
            "num_residual_blocks",
            "attention_resolutions",
            "feature_dim",
            "max_features",
        )
    },
    **{key: _unbuilt("", _UNET_TYPES, "2026-11-30", _UNET_NO_LATENT) for key in ("latent_dim", "z_dim")},
    "width": _renamed("hidden_channels", ("q_fno",), "2026-11-23", "one name per parameter"),
    "embed_dim": _renamed("d_model", ("kspace_gpt",), "2026-11-23", "one name per parameter"),
}


MODEL_KWARG_RELOCATIONS: dict[str, tuple[Relocation, ...]] = {
    key: (rec,) if isinstance(rec, Relocation) else rec for key, rec in _ENTRIES.items()
}
for _key, _recs in RENAME_ENTRIES.items():
    MODEL_KWARG_RELOCATIONS[_key] = (*MODEL_KWARG_RELOCATIONS.get(_key, ()), *_recs)


def validate_relocation_scopes(
    table: Mapping[str, tuple[Relocation, ...]], known_model_types: frozenset[str] | set[str]
) -> None:
    """Raise ``ValueError`` unless every key's records are well scoped.

    Only a renamed, child, unbuilt or moved record is scoped, and all but a moved one must
    be; a key holds at most one unscoped record, never beside a scoped one; the scopes of
    one key are pairwise disjoint on (model_type, backbone_type)
    and name registered model_types. A child record names only ``<slot>.type`` and
    ``<slot>.params.<name>`` targets (``*`` spreads a dict, ``{key}`` names the key), or the
    bare ``<slot>`` to reshape a flat mapping.
    """
    for key, recs in table.items():
        scoped = [r for r in recs if r.models]
        for rec in recs:
            must = rec.kind in ("renamed", "child", "unbuilt")
            if (must and not rec.models) or (rec.models and not must and rec.kind != "moved"):
                raise ValueError(
                    f"relocation of {key!r}: only a renamed, child, unbuilt or moved record is "
                    f"scoped, and all but a moved one must name its model_types "
                    f"(kind={rec.kind!r}, models={rec.models!r})."
                )
            bad = [p for p in targets(rec) if rec.kind == "child" and not _CHILD_TARGET.fullmatch(p)]
            if bad or (rec.kind != "child" and not isinstance(rec.canonical, str)):
                raise ValueError(
                    f"relocation of {key!r}: {bad or rec.canonical!r} is not a valid target; a "
                    "child record names '<slot>.type' or '<slot>.params.<name>'."
                )
        if len(recs) - len(scoped) > 1 or (scoped and len(scoped) != len(recs)):
            raise ValueError(
                f"relocation of {key!r}: at most one unscoped record, and none beside a scoped one."
            )
        for rec in recs:
            if rec.backbones and not rec.models:
                raise ValueError(f"relocation of {key!r}: a backbone scope needs its model_types.")
        overlap = sorted(
            {
                m
                for i, a in enumerate(scoped)
                for b in scoped[i + 1 :]
                if not a.backbones or not b.backbones or set(a.backbones) & set(b.backbones)
                for m in set(a.models) & set(b.models)
            }
        )
        if overlap:
            raise ValueError(f"relocation of {key!r}: scopes overlap on {overlap}.")
        seen = {m for rec in scoped for m in rec.models}
        unknown = sorted(seen - set(known_model_types))
        if unknown:
            raise ValueError(
                f"relocation of {key!r} is scoped to unregistered model_types {unknown}."
            )


_ANY: Any = object()


@functools.cache
def _scopes_validated() -> bool:
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    validate_relocation_scopes(MODEL_KWARG_RELOCATIONS, set(MODEL_REGISTRY))
    return True


def relocation_for(
    key: str, model_type: str, value: Any = _ANY, backbone: str | None = None
) -> Relocation | None:
    """The one record binding ``key`` under ``model_type``; ``None`` when none does.

    A scoped record binds only its own model_types (and, when it names backbones, only a
    ``backbone`` among them); a ``when="scalar"`` one only a ``value``
    that is not a mapping and a ``when="flat"`` one only a mapping that is not a node (every
    value, when none is given). Raises ``ValueError`` when the key's records are misscoped
    (overlap, global beside scoped, unregistered model_type).
    """
    recs = MODEL_KWARG_RELOCATIONS.get(key, ())
    if any(r.models for r in recs):
        _scopes_validated()
    return next(
        (
            r
            for r in recs
            if (not r.models or model_type in r.models)
            and (not r.backbones or backbone in r.backbones)
            and binds(r, value)
        ),
        None,
    )


def record_for(
    key: str, value: Any, schema: Any, model_type: str, backbone: str | None = None
) -> Relocation | None:
    """The relocation of ``key``; a key the constructor does not name falls to the ``*`` record."""
    rec = relocation_for(key, model_type, value, backbone)
    if rec is None and key != REST_KEY and (schema is None or not schema.declares(key)):
        rec = relocation_for(REST_KEY, model_type, backbone=backbone)
    return rec
