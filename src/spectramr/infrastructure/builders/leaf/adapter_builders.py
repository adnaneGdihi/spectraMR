"""Builds runtime adapter chains from a validated ``adapters:`` YAML block.

The chain is a ``dict[hook_name, list[Adapter]]`` that the strategy
applies at the corresponding insertion points. The audit
(``check_data_model_compatibility`` in
``src/infrastructure/validation/config_health_checker.py``) has already
verified the chain is valid and bridges the declared mismatch — this
builder just instantiates it.

Because adapter classes are registered with ``@register_adapter`` and
expose a standard ``__call__(x)`` shape, the builder is a thin wrapper
over the registry. See
``docs/superpowers/specs/2026-05-05-experiment-spec-card-and-adapters-design.md``.
"""

from __future__ import annotations

import logging
from typing import Any

from spectramr.config.schemas.adapters import AdaptersConfigSchema
from spectramr.data.adapters.registry import (
    PostModelContext,
    get_adapter,
    get_adapter_capabilities,
)
from spectramr.models.capabilities import VALID_INSERTION_POINTS

logger = logging.getLogger(__name__)


HOOKS: tuple[str, ...] = (
    "pre_model",
    "post_model",
    "pre_loss_target",
    "pre_metric",
)


class AdapterChainBuilder:
    """Materialize ``adapters:`` YAML into a hook→[adapter,...] dict.

    Returns an empty dict when the config has no ``adapters:`` block,
    so callers can ``chain.get(hook, [])`` without conditional branches.
    """

    def __init__(self, adapters_cfg: AdaptersConfigSchema | None):
        self._cfg = adapters_cfg

    def build(self) -> dict[str, list[Any]]:
        # Force-import the adapters package so concrete adapters register
        # before the registry lookups below.
        import spectramr.data.adapters  # noqa: F401

        result: dict[str, list[Any]] = {h: [] for h in HOOKS}
        if self._cfg is None:
            return result
        for hook in HOOKS:
            steps = getattr(self._cfg, hook, None) or []
            for step in steps:
                if not getattr(step, "enabled", True):
                    continue
                # Defense-in-depth: re-validate the step is allowed at this
                # hook even though the audit already checked. A live mismatch
                # at strategy setup time is better than a silent no-op.
                caps = get_adapter_capabilities(step.name)
                if caps is not None and caps.insertion_points and hook not in caps.insertion_points:
                    raise ValueError(
                        f"Adapter {step.name!r} is not allowed at hook {hook!r}; "
                        f"declared insertion_points={caps.insertion_points}."
                    )
                cls = get_adapter(step.name)
                # Forward all step kwargs except `name`/`enabled` to the
                # adapter constructor.
                init_kwargs = {
                    k: v for k, v in step.model_dump().items() if k not in ("name", "enabled")
                }
                try:
                    instance = cls(**init_kwargs)
                except TypeError as exc:
                    raise TypeError(
                        f"Adapter {step.name!r} constructor rejected kwargs {init_kwargs}: {exc}"
                    ) from exc
                result[hook].append(instance)
                logger.info(
                    "Adapter built: %s @ %s (kwargs=%s)",
                    step.name,
                    hook,
                    init_kwargs,
                )
        return result


def apply_chain(chain: list[Any], x: Any) -> Any:
    """Sequentially apply each adapter in the chain to ``x``.

    Adapters are callable (the registry's :class:`Adapter` Protocol) —
    plain functional adapters and ``nn.Module`` subclasses both work.
    """
    for adapter in chain:
        x = adapter(x)
    return x


def declared_chain_domain(adapters_cfg: AdaptersConfigSchema | None, hook: str) -> str | None:
    """The domain the declared ``hook`` chain leaves its tensor in, or ``None`` if no step changes it.

    Read from the registered ``bridges_from``/``bridges_to`` of each enabled step, so the
    answer is the chain's declaration rather than a guess from tensor shapes.
    """
    import spectramr.data.adapters  # noqa: F401  (registers the adapters)

    domain = None
    for step in getattr(adapters_cfg, hook, None) or []:
        caps = get_adapter_capabilities(step.name) if getattr(step, "enabled", True) else None
        if caps is None:
            continue
        to = caps.bridges_to.get("domain")
        if to is not None and to != caps.bridges_from.get("domain"):
            domain = str(to)
    return domain


def apply_pre_model(chains: dict[str, list[Any]], input_batch: Any) -> Any:
    """Apply the ``pre_model`` chain to the model input; train and validation both call this.

    The target is never touched here: it is transformed only by ``pre_loss_target``
    (see :func:`apply_pre_loss_target`).
    """
    chain = chains.get("pre_model") or []
    if not chain or input_batch is None:
        return input_batch
    return apply_chain(chain, input_batch)


def apply_pre_loss_target(chains: dict[str, list[Any]], target_batch: Any) -> Any:
    """Apply the ``pre_loss_target`` chain to the ground truth (the one owner, train and validation)."""
    chain = chains.get("pre_loss_target") or []
    if not chain or target_batch is None:
        return target_batch
    return apply_chain(chain, target_batch)


def apply_post_model(
    chains: dict[str, list[Any]], output: Any, context: PostModelContext
) -> Any:
    """Apply the ``post_model`` chain to the generator output; train and validation both call this.

    An adapter that needs a batch shape (a gather's depth, an unflatten's ``h, w``) derives
    its call kwargs from ``context`` through ``post_model_kwargs``, which raises when the
    shape is absent.
    """
    chain = chains.get("post_model") or []
    if not chain or output is None:
        return output
    for adapter in chain:
        derive = getattr(adapter, "post_model_kwargs", None)
        output = adapter(output, **(derive(context) if derive is not None else {}))
    return output


__all__ = [
    "HOOKS",
    "AdapterChainBuilder",
    "PostModelContext",
    "apply_chain",
    "apply_post_model",
    "apply_pre_loss_target",
    "apply_pre_model",
    "declared_chain_domain",
]
# VALID_INSERTION_POINTS re-exported for callers that need to validate
# YAML hook names against the canonical set.
assert set(HOOKS) == set(VALID_INSERTION_POINTS), "HOOKS and VALID_INSERTION_POINTS must agree."
