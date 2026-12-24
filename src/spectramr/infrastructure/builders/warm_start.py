"""The one reader of ``model.warm_start``.

``ModelBuilder`` loads the stage-1 autoencoder and the pretrained backbone from what
:func:`resolve_warm_start` returns, and :func:`inject_warm_start` gives a constructor
that names ``vae_checkpoint_path`` or ``freeze_vae`` the declared value. The legacy
``model.model_kwargs`` spellings are refused (``model_kwarg_relocations``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["WarmStart", "inject_warm_start", "resolve_warm_start"]

#: The fields a constructor may also receive, when it names them.
_CONSTRUCTOR_FIELDS: tuple[str, ...] = ("vae_checkpoint_path", "freeze_vae")


@dataclass(frozen=True)
class WarmStart:
    """The resolved warm start of one build.

    Attributes:
        vae_checkpoint_path: The stage-1 autoencoder checkpoint, or ``None``.
        freeze_vae: Whether the loaded autoencoder is frozen (default on).
        backbone_checkpoint: The pretrained backbone checkpoint, or ``None``.
        declared: The fields the arm wrote.
        source: ``"model.warm_start"``, or ``None`` (nothing declared).
        mean_checkpoint: The trained mean network of a posterior head, or ``None``.
    """

    vae_checkpoint_path: str | None = None
    freeze_vae: bool = True
    backbone_checkpoint: str | None = None
    declared: frozenset[str] = frozenset()
    source: str | None = None
    mean_checkpoint: str | None = None

    def path_of(self, field: str) -> str:
        """The YAML path the arm declared ``field`` at, for error messages."""
        return f"{self.source or 'model.warm_start'}.{field}"

    def as_provenance(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "vae_checkpoint_path": self.vae_checkpoint_path,
            "freeze_vae": self.freeze_vae,
            "backbone_checkpoint": self.backbone_checkpoint,
            "mean_checkpoint": self.mean_checkpoint,
        }


def resolve_warm_start(model_cfg: Any) -> WarmStart:
    """``model_cfg``'s warm start, from ``model.warm_start``."""
    block = getattr(model_cfg, "warm_start", None)
    if block is None:
        return WarmStart()
    return WarmStart(
        vae_checkpoint_path=block.vae_checkpoint_path,
        freeze_vae=bool(block.freeze_vae),
        backbone_checkpoint=block.backbone_checkpoint,
        mean_checkpoint=block.mean_checkpoint,
        declared=frozenset(block.model_fields_set),
        source="model.warm_start",
    )


def inject_warm_start(
    kwargs: dict[str, Any], model_cfg: Any, accepted: frozenset[str], owners: dict[str, str]
) -> None:
    """Inject the declared fields ``accepted`` names into ``kwargs``.

    Only a declared field is injected, so an undeclared one keeps the constructor's default.
    Every injected field is recorded in ``owners`` as the block's.
    """
    warm = resolve_warm_start(model_cfg)
    for field in _CONSTRUCTOR_FIELDS:
        if field in warm.declared and field in accepted:
            kwargs[field] = getattr(warm, field)
            owners[field] = "model.warm_start"
