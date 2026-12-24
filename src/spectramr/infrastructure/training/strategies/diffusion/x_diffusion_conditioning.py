"""Cross-modal condition encoder and setup of XDiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.owned_param_groups import add_owned_param_group


class _CrossModalConditionEncoder(torch.nn.Module):
    """Maps a source-modality image to a spatial conditioning embedding.

    A small lazy conv stem: the input channel count is bound on the first
    forward (so it adapts to whatever the source modality provides), then the
    body produces an ``embedding_dim``-channel feature map spatially aligned
    with the input. The strategy feeds this ``z_cond`` to the diffusion
    generator's ``forward`` (when the generator accepts a condition kwarg).

    It is owned by :class:`XDiffusionTrainingStrategy` as a plain attribute
    (the *strategy* is not an ``nn.Module``); the strategy registers this
    module's parameters on the generator optimizer so they train.
    """

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        # LazyConv2d binds in_channels on first forward — robust to whatever
        # channel count the source modality arrives with.
        self.stem = torch.nn.LazyConv2d(self.embedding_dim, kernel_size=3, padding=1)
        self.act = torch.nn.SiLU()
        self.proj = torch.nn.Conv2d(self.embedding_dim, self.embedding_dim, kernel_size=1)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return self.proj(self.act(self.stem(source)))


def _setup_strategy_specific_components(self) -> None:
    """Initialize X-Diffusion-specific components and perform validation.

    Reads the optional ``training.diffusion.cross_modal`` block. When the
    block is enabled, every advertised knob is read + validated (raising on
    an unknown ``condition_encoder``) + stamped into
    ``self.cross_modal_provenance`` (pitfall #15), and a strategy-owned
    condition encoder is built, moved to ``self.device`` and registered on
    the generator optimizer so its parameters actually train.
    """
    self._verify_strategy_config()
    self._log_config_features(self.logging_service)
    self._refuse_unread_schedule_knobs()

    # Defaults so downstream code can always read these attributes even when
    # cross-modal conditioning is disabled (the common path).
    self.condition_encoder: torch.nn.Module | None = None
    self.cross_modal_provenance: dict[str, Any] = {}
    self._condition_forward_kwarg: str | None = None

    self._setup_cross_modal_conditioning()


def _refuse_unread_schedule_knobs(self) -> None:
    """The schedule and objective are fixed (cosine ᾱ, x0-prediction); a different declaration raises."""
    diffusion = self.config.training.diffusion
    written = set(getattr(diffusion, "model_fields_set", ()) or ())
    fixed = {"noise_schedule": "cosine", "prediction_type": "sample"}
    for field, value in fixed.items():
        declared = getattr(diffusion, field, None)
        declared = str(getattr(declared, "value", declared)).lower()
        if field in written and declared != value:
            raise ConfigurationError(
                f"X-Diffusion implements training.diffusion.{field}={value!r} only; "
                f"got {declared!r}."
            )
    unread = sorted({"beta_start", "beta_end"} & written)
    if unread:
        raise ConfigurationError(
            f"X-Diffusion's cosine schedule reads no {unread}; remove them from training.diffusion."
        )


def _condition_embedding(self, z_cond: torch.Tensor, cond_kwarg: str) -> torch.Tensor:
    """The encoder's spatial map, as the tokens a ``conditioning`` generator attends over."""
    if cond_kwarg != "conditioning" or z_cond.dim() != 4:
        return z_cond
    return torch.nn.functional.adaptive_avg_pool2d(z_cond, (8, 8)).flatten(2).transpose(1, 2)


def _resolve_cross_modal_config(self) -> dict[str, Any] | None:
    """Return the ``training.diffusion.cross_modal`` block, or None."""
    return self._cross_modal_block(self.config)


def _cross_modal_block(config: Any) -> dict[str, Any] | None:
    """The ``training.diffusion.cross_modal`` block of ``config``, or None.

    The block lives inside the free-form ``training.diffusion`` mapping (or
    is exposed as an attribute on a typed diffusion config). Returns None
    when the block is absent or explicitly disabled, so the strategy stays a
    plain single-modality denoiser and advertises no unread knob.
    """
    diffusion_cfg = config.training.diffusion if config.training is not None else None
    if diffusion_cfg is None:
        return None

    if isinstance(diffusion_cfg, dict):
        block = diffusion_cfg.get("cross_modal")
    else:
        block = getattr(diffusion_cfg, "cross_modal", None)
    if block is None:
        return None

    if not isinstance(block, dict):
        # Typed sub-config object — coerce to a plain dict of its fields.
        block = (
            block.model_dump()
            if hasattr(block, "model_dump")
            else {k: getattr(block, k) for k in vars(block)}
        )

    if not block.get("enabled", True):
        return None
    return block


def _setup_cross_modal_conditioning(self) -> None:
    """Build + register the condition encoder when cross-modal is enabled."""
    block = self._resolve_cross_modal_config()
    if block is None:
        return

    # --- Read + validate each advertised knob (raise on unknown, #9) ------
    encoder_type = str(block.get("condition_encoder", "conv"))
    if encoder_type not in self._VALID_CONDITION_ENCODERS:
        raise ConfigurationError(
            "X-Diffusion cross_modal.condition_encoder must be one of "
            f"{self._VALID_CONDITION_ENCODERS}, got {encoder_type!r}"
        )

    embedding_dim = int(block.get("condition_embedding_dim", 64))
    if embedding_dim <= 0:
        raise ConfigurationError(
            "X-Diffusion cross_modal.condition_embedding_dim must be a "
            f"positive int, got {embedding_dim!r}"
        )

    target_modalities = list(block.get("target_modalities", []) or [])
    num_contrasts = int(block.get("num_contrasts") or len(target_modalities) or 1)
    if num_contrasts <= 0:
        raise ConfigurationError(
            f"X-Diffusion cross_modal.num_contrasts must be a positive int, got {num_contrasts!r}"
        )
    source_modality = block.get("source_modality")

    # --- Build the strategy-owned encoder (lazy: in_channels at 1st call) --
    # The strategy is NOT an nn.Module, so we hold the module as a plain
    # attribute and register its params on opt_g (env.opt_g is read-only).
    self.condition_encoder = _CrossModalConditionEncoder(embedding_dim=embedding_dim)
    device = getattr(self, "device", None)
    if device is not None:
        self.condition_encoder = self.condition_encoder.to(device)

    opt_g = getattr(self.env, "opt_g", None) if self.env is not None else None
    if opt_g is not None and hasattr(opt_g, "add_param_group"):
        add_owned_param_group(
            self,
            opt_g,
            {"params": list(self.condition_encoder.parameters())},
            owner="its cross-modal condition encoder",
        )

    # --- Stamp resolved knobs into provenance (#15) -----------------------
    self.cross_modal_provenance = {
        "enabled": True,
        "condition_encoder": encoder_type,
        "condition_embedding_dim": embedding_dim,
        "source_modality": source_modality,
        "target_modalities": target_modalities,
        "num_contrasts": num_contrasts,
    }
    self.logging_service.log_info(
        "X-Diffusion cross-modal conditioning enabled",
        extra=dict(self.cross_modal_provenance),
    )


def _resolve_condition_forward_kwarg(self, gen_forward: Any) -> str:
    """Return the generator-forward kwarg that carries ``z_cond``.

    Resolved (and cached) lazily on the first conditioned step. Raises if
    cross-modal conditioning is enabled but the generator's ``forward``
    accepts none of ``cond`` / ``context`` / ``condition`` — we never
    silently drop the condition embedding (pitfall #9).
    """
    if self._condition_forward_kwarg is not None:
        return self._condition_forward_kwarg

    from spectramr.infrastructure.training.strategies.mixins.utils import (
        _callable_accepts_kwarg,
    )

    for kwarg in self._CONDITION_FORWARD_KWARGS:
        if _callable_accepts_kwarg(gen_forward, kwarg):
            self._condition_forward_kwarg = kwarg
            return kwarg

    raise ConfigurationError(
        "X-Diffusion cross-modal conditioning is enabled but the generator "
        f"forward accepts none of {self._CONDITION_FORWARD_KWARGS}; cannot "
        "feed the source-modality embedding (refusing to silently drop it)."
    )
