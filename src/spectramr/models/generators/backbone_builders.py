"""Registry of ``backbone_type`` builders for ``FourierBridgeNetwork``.

Every backbone the generator can build registers here, and ``FourierBridgeNetwork``
performs one lookup. :func:`build_backbone` derives its refusal message from what is
actually reachable. The former ``if/elif`` branches live in ``chain_backbone_builders``
and ``chain_transformer_builders``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch.nn as nn

from spectramr.models.generators.backbone_capabilities import (
    BackboneCapabilities,
    declare_capabilities,
)
from spectramr.models.generators.backbone_params import HATParams


@dataclass(frozen=True)
class BackboneBuildContext:
    """Everything a registered builder is allowed to depend on.

    A frozen record rather than the raw ``**kwargs`` dict so a builder cannot
    consume a key the next builder needed -- the chain above pops from a shared
    dict, and the ordering coupling that creates is invisible until a backbone is
    reordered.
    """

    in_channels: int
    out_channels: int
    features: tuple[int, ...]
    img_size: tuple[int, int]
    feature_domain: str
    # The generator's contrast embedding (``nn.Embedding(num_contrasts,
    # time_embedding_dim)``) is built at ``time_embedding_dim`` width, which
    # ``FourierBridgeNetwork.__init__`` passes explicitly rather than through
    # ``backbone_kwargs`` -- so it never reaches a node's params. A builder
    # that needs to size a contrast projection at construction time reads it
    # from here instead. ``None`` means "the caller did not declare a
    # contrast width", not "no contrast conditioning" -- a backbone still
    # raises if it receives a ``contrast_emb`` it cannot reconcile.
    contrast_emb_dim: int | None = None
    # Whether the leading ``kspace_channels`` real channels the backbone receives are
    # ``log1p``-compressed k-space. ``None`` means the caller did not say, and a
    # k-space-domain stem that derives an image view by FFT refuses to guess.
    kspace_log_scaled: bool | None = None
    kspace_channels: int | None = None
    # Trailing real channels holding the generator's k-space geometry planes.
    geometry_channels: int = 0
    # The generator's diffusion time-embedding width, for a builder that sizes its own time MLP.
    time_embedding_dim: int | None = None
    # The bridge's UNetConfig and the image size as declared (before tuple normalisation), for the
    # builders that were the bridge's own branches.
    config: Any = None
    declared_img_size: Any = None
    # ``use_complex_conv`` as the arm declared it.
    use_complex_conv: bool = False
    # ``data.acquisition.phase_encode_axis``: the axis a line-token backbone tokenises along.
    phase_encode_axis: int | None = None
    # Real channels of a prepended source-contrast reference; the generator owns the knob.
    reference_channels: int = 0
    # The ``use_complex_conv`` the generator forwards to a backbone that reads it: the declared
    # value, or the pure-k-space default; ``None`` when neither applies (the class keeps its own).
    forwarded_complex_conv: bool | None = None
    # The generator-owned keys ComplexUNet reads (attention, feature norm, radial-band tokens,
    # derived geometry planes, reference width), bound into it by the generator.
    bound: dict[str, Any] = field(default_factory=dict)
    # ``physics.data_consistency.weight``, resolved by the generator: the one owner of the weight.
    dc_weight: float | None = None

    @property
    def width(self) -> int:
        """First feature width -- the model's base embedding dimension."""
        return int(self.features[0])

    @property
    def side(self) -> int:
        """Square side used for position-table sizing."""
        return int(self.img_size[0])

    @property
    def derived_heads(self) -> int:
        """The head count derived from ``width``, for a backbone that declared none."""
        return max(1, self.width // 64)


BACKBONE_BUILDERS: dict[str, Callable[..., nn.Module]] = {}

#: The pydantic params model of each backbone (``backbone: {type, params}``).
BACKBONE_PARAMS: dict[str, type] = {}


def register_backbone(
    *names: str,
    capabilities: BackboneCapabilities | None = None,
    params: type | None = None,
) -> Callable[[Callable[..., nn.Module]], Callable[..., nn.Module]]:
    """Bind one builder to one or more ``backbone_type`` spellings and record what it reads.

    ``params`` is the model of the node's ``params``; the builder then takes ``(ctx, params)``.
    """

    def decorate(builder: Callable[[BackboneBuildContext], nn.Module]):
        for name in names:
            if name in BACKBONE_BUILDERS:
                raise ValueError(
                    f"backbone_type {name!r} is already registered by "
                    f"{BACKBONE_BUILDERS[name].__module__}; two builders for one "
                    "name means the winner depends on import order."
                )
        declare_capabilities(names, capabilities or BackboneCapabilities())
        for name in names:
            BACKBONE_BUILDERS[name] = builder
            if params is not None:
                BACKBONE_PARAMS[name] = params
        return builder

    return decorate


def backbone_params_model(name: str) -> type | None:
    """The params model of ``name``; ``None`` for a backbone that still takes flat kwargs."""
    return BACKBONE_PARAMS.get(name)


def registered_backbone_names() -> tuple[str, ...]:
    """Every name this registry can build, sorted."""
    return tuple(sorted(BACKBONE_BUILDERS))


def build_backbone(
    backbone_type: str,
    ctx: BackboneBuildContext,
    params: Mapping[str, Any] | None = None,
) -> nn.Module:
    """Build a registered backbone, or raise naming everything reachable.

    A migrated backbone (one with a params model) validates ``params`` through it and its
    builder takes ``(ctx, params)``; any other takes ``ctx`` and ignores ``params``.
    """
    builder = BACKBONE_BUILDERS.get(backbone_type)
    if builder is None:
        reachable = registered_backbone_names()
        raise ValueError(f"Unknown backbone_type {backbone_type!r}. Supported: {reachable}.")
    model = BACKBONE_PARAMS.get(backbone_type)
    if model is None:
        return builder(ctx)
    return builder(ctx, model.model_validate(dict(params or {})))


def log_scaled_stem_channels(ctx: BackboneBuildContext) -> int:
    """Real channels of compressed k-space a stem must decompress before its image view."""
    if ctx.feature_domain != "kspace":
        return 0  # the bridge already decompressed before its entry ifft2c
    if ctx.kspace_log_scaled is None:
        raise ValueError(
            "A k-space-domain transformer stem derives its image view by ifft2c, which is "
            "only the image when the k-space is linear; the build context must declare "
            "kspace_log_scaled (data.processing.enable_log_scaling)."
        )
    if not ctx.kspace_log_scaled:
        return 0
    if ctx.kspace_channels is None:
        # in_channels also counts S-map and geometry channels, which are never compressed.
        raise ValueError(
            "A log-scaled k-space stem must be told how many leading channels are compressed "
            "k-space (reference + target coils); the build context declares no kspace_channels."
        )
    return int(ctx.kspace_channels)


@register_backbone("hat", params=HATParams)
def _build_hat(ctx: BackboneBuildContext, params: HATParams) -> nn.Module:
    from spectramr.models.generators.hat_backbone import HATBackbone

    def declared(value, default):
        return default if value is None else value

    return HATBackbone(
        in_channels=ctx.in_channels,
        out_channels=ctx.out_channels,
        dim=ctx.width,
        depth=declared(params.num_layers, 6),
        heads=declared(params.num_heads, ctx.derived_heads),
        window_size=declared(params.window_size, 8),
        cab_weight=declared(params.cab_weight, 0.05),
        feature_domain=ctx.feature_domain,
        max_timesteps=params.max_timesteps,
        contrast_emb_dim=ctx.contrast_emb_dim,
        log_scaled_channels=log_scaled_stem_channels(ctx),
        geometry_channels=ctx.geometry_channels,
    )


from spectramr.models.generators import (  # noqa: E402
    chain_backbone_builders,  # noqa: F401
    chain_transformer_builders,  # noqa: F401
    reference_backbone_builders,  # noqa: F401
    score_prior_backbone_builders,  # noqa: F401
    sense_combined_backbone,  # noqa: F401
    transformer_backbone_builders,  # noqa: F401
    unrolled_backbone_builders,  # noqa: F401
)
