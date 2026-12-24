"""Planted Python mutants for test_bend_validation_mirrors_training: one per route.

Each entry is ``(seat, factory)``. ``train_step`` replaces ``BaseTrainingStrategy.train_step``,
``validation`` replaces ``metrics_mixin.validation_prepared_input`` and ``prepare`` is the
body the observer runs as ``KspaceMixin._prepare_model_input`` in both phases.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from validation_mirror_harness import REAL_PREPARE

from spectramr.infrastructure.training.strategies import base
from spectramr.infrastructure.training.strategies.mixins import metrics_mixin as mm
from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin


def _forced(flag: bool) -> Callable:
    real = base.BaseTrainingStrategy.train_step

    def train_step(self: Any, *a: Any, **k: Any) -> Any:
        self.prepares_model_input = flag
        return real(self, *a, **k)

    return train_step


def _validated_with(edit: Callable[[Any], None]) -> Callable:
    """The real validation_prepared_input, run on a config ``edit`` changed for the call."""
    real = mm.validation_prepared_input

    def prepared(strategy: Any, x: Any) -> Any:
        edit(strategy.config)
        return real(strategy, x)

    return prepared


def _swap_domain(cfg: Any) -> None:
    md = (cfg.model.model_domain or "image").lower()
    cfg.model.model_domain = {"image": "kspace", "kspace": "image"}.get(md, md)


def _drop_bridge(cfg: Any) -> None:
    cfg.adapters = None


def _prepared_with(edit: Callable[[Any, Any], None]) -> Callable:
    """The real conversion, run on a config ``edit(config, data)`` changed for the call."""

    def prepare(self: Any, data: Any) -> Any:
        edit(self.config, data)
        return REAL_PREPARE(self, data)

    return prepare


def _two_channels_only(cfg: Any, x: Any) -> None:
    """The pre-2026-06-28 guard: only a 2-channel stack read as k-space (the doubled brain)."""
    if isinstance(x, torch.Tensor) and not x.is_complex() and x.dim() == 4 and x.shape[1] != 2:
        cfg.model.input_type = "image"


def _undeclared_is_kspace(cfg: Any, x: Any) -> None:
    if cfg.model.model_domain is None:
        cfg.model.model_domain = "kspace"


def _other_is_image(cfg: Any, x: Any) -> None:
    if (cfg.model.model_domain or "image").lower() not in ("image", "kspace"):
        cfg.model.model_domain = "image"


def _refusal_dropped(self: Any, data: Any) -> Any:
    try:
        return REAL_PREPARE(self, data)
    except ValueError:
        return data


def _mapping_whole(self: Any, data: Any) -> Any:
    return data if isinstance(data, dict) else REAL_PREPARE(self, data)


MUTANTS: dict[str, tuple[str, Callable[[], Callable]]] = {
    "train_ignores_declaration": ("train_step", lambda: _forced(True)),
    "train_drops_declared_preparation": ("train_step", lambda: _forced(False)),
    "validation_ignores_declaration": (
        "validation", lambda: lambda s, x: KspaceMixin._prepare_model_input(s, x)
    ),
    "validation_flips_model_domain": ("validation", lambda: _validated_with(_swap_domain)),
    "validation_ignores_bridge": ("validation", lambda: _validated_with(_drop_bridge)),
    "stacked_needs_two_channels": ("prepare", lambda: _prepared_with(_two_channels_only)),
    "undeclared_domain_is_kspace": ("prepare", lambda: _prepared_with(_undeclared_is_kspace)),
    "other_domain_read_as_image": ("prepare", lambda: _prepared_with(_other_is_image)),
    "bridge_refusal_dropped": ("prepare", lambda: _refusal_dropped),
    "mapping_passed_whole": ("prepare", lambda: _mapping_whole),
}  # fmt: skip


LAW_SET = "execute/validation_mirrors_training"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "train_ignores_declaration": (
        "declared_off_never_prepares",
        "    case Train{}:\n      gate(d, s, it, m, br)",
        "    case Train{}:\n      prepare(s, it, m, br)",
    ),
    "validation_ignores_declaration": (
        "validation_mirrors_training",
        "    case Val{}:\n      gate(d, s, it, m, br)",
        "    case Val{}:\n      prepare(s, it, m, br)",
    ),
    "validation_reads_stacked_as_kspace": (
        "validation_mirrors_training",
        "    case Val{}:\n      gate(d, s, it, m, br)",
        "    case Val{}:\n      gate(d, s, True{}, m, br)",
    ),
    "validation_ignores_bridge": (
        "validation_mirrors_training",
        "    case Val{}:\n      gate(d, s, it, m, br)",
        "    case Val{}:\n      gate(d, s, it, m, False{})",
    ),
    "declaration_never_prepares": (
        "conversion_follows_the_domains",
        "    case True{}:\n      prepare(s, it, m, br)",
        "    case True{}:\n      AsLoaded{}",
    ),
    "complex_read_as_image": (
        "conversion_follows_the_domains",
        "tensor(br, True{}, m)",
        "tensor(br, False{}, m)",
    ),
    "stacked_ignores_input_type": (
        "conversion_follows_the_domains",
        "tensor(br, it, m)",
        "tensor(br, False{}, m)",
    ),
    "plain_read_by_input_type": (
        "conversion_follows_the_domains",
        "tensor(br, False{}, m)",
        "tensor(br, it, m)",
    ),
    "image_model_skips_ifft": (
        "conversion_follows_the_domains",
        "    case True{}:\n      ToImage{}",
        "    case True{}:\n      Kept{}",
    ),
    "kspace_model_skips_fft": (
        "conversion_follows_the_domains",
        "    case False{}:\n      ToKspace{}",
        "    case False{}:\n      Kept{}",
    ),
    "kspace_model_inverts": (
        "conversion_follows_the_domains",
        "        case Kspace{}:\n          to_kspace_model(k)",
        "        case Kspace{}:\n          to_image_model(k)",
    ),
    "undeclared_falls_to_kspace": (
        "undeclared_model_domain_is_image",
        "    case Undeclared{}:\n      to_image_model(k)",
        "    case Undeclared{}:\n      to_kspace_model(k)",
    ),
    "bridge_ignored": (
        "bridge_defers_or_refuses",
        "    case True{}:\n      match k:\n        case True{}:\n          Refused{}\n        case False{}:\n          Kept{}",
        "    case True{}:\n      convert(k, m)",
    ),
    "bridged_kspace_admitted": (
        "bridge_defers_or_refuses",
        "          Refused{}",
        "          Kept{}",
    ),
    "bridged_image_transformed_twice": (
        "bridge_defers_or_refuses",
        "          Kept{}\n    case False{}:\n      convert(k, m)",
        "          ToKspace{}\n    case False{}:\n      convert(k, m)",
    ),
    "mapping_left_unpicked": (
        "mapping_input_is_picked",
        "    case Mapping{}:\n      Picked{}",
        "    case Mapping{}:\n      AsLoaded{}",
    ),
    "other_domain_read_as_image": (
        "unknown_model_domain_refuses",
        "    case Other{}:\n      Refused{}",
        "    case Other{}:\n      to_image_model(k)",
    ),
}
