"""``initialize_weights``: the one owner of ``model.initialization``.

Called on the bare generator after construction and before any checkpoint or EMA restore
(``ModelBuilder.build_generator`` and the ``audit --probe`` builder). It writes only the
parameters an exact-type handler names (:mod:`.targets`), draws from its own CPU generator,
and skips what a module declared (:mod:`.protection`). Planning lives in :mod:`.planning`,
the conflict detector in :mod:`.conflicts`.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import TYPE_CHECKING

import torch
from torch import nn

from .conflicts import InitializationConflict, refuse_conflicts
from .planning import Planned, plan_initialization
from .protection import lazy_layer_reason
from .report import InitializationReport, initial_weights_sha256, unhashable_reason
from .schemes import InitScheme, resolve_init_scheme, scheme_gain

if TYPE_CHECKING:
    from spectramr.config.schemas.initialization import InitializationConfigSchema

__all__ = ["InitializationConflict", "initialize_weights", "refuse_non_default_scheme"]

logger = logging.getLogger(__name__)


def refuse_non_default_scheme(config: InitializationConfigSchema, owner: str, why: str) -> None:
    """Raise when ``config`` names a non-default scheme that ``owner`` cannot honour."""
    if resolve_init_scheme(config.scheme).real is not None:
        raise ValueError(
            f"model.initialization is not supported by {owner}: {why}; "
            f"scheme {config.scheme!r} would not reach every layer. Set "
            "model.initialization.scheme: default."
        )


def initialize_weights(
    model: nn.Module, config: InitializationConfigSchema, *, seed: int, role: str = "generator"
) -> InitializationReport:
    """Apply ``config.scheme`` to ``model`` in place and report what was written.

    ``scheme: default`` makes no draws and no writes; the report still carries the hash,
    or ``None`` with the reason when the weights have no value yet (meta or lazy).

    Raises:
        InitializationConflict: An undeclared deliberate initialisation (see :mod:`.conflicts`).
        ValueError: A non-default scheme that re-initialised nothing, a wrapped model, or a
            model that declares it builds layers after construction.
        RuntimeError: A meta-device or uninitialised (lazy) parameter under a non-default scheme.
    """
    scheme = resolve_init_scheme(config.scheme)
    if scheme.real is None:
        return _report(model, role, scheme.name, {}, None, {}, 0, {}, {})

    _refuse_unbuildable(model)
    plan = plan_initialization(model, config)
    refuse_conflicts(plan.items, config)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    written: dict[str, int] = defaultdict(int)
    numel = 0
    with torch.no_grad():
        for item in plan.items:
            _draw_weights(item, scheme, config, gen)
            for bias in item.biases:
                bias.zero_()
            tensors = item.weights + item.biases
            written[type(item.module).__name__] += len(tensors)
            numel += sum(t.numel() for t in tensors)

    skipped = {k: tuple(v) for k, v in plan.skipped.items()}
    if not any(item.weights for item in plan.items):
        raise ValueError(
            f"model.initialization scheme {scheme.name!r} re-initialised nothing on "
            f"{type(model).__name__}: no writable layer of kinds {list(config.targets)} "
            f"(registered and not protected); skipped: { {k: len(v) for k, v in skipped.items()} }"
        )
    resolved = {name: getattr(config, name) for name in sorted(scheme.reads)}
    if "nonlinearity" in scheme.reads:
        resolved["gain"] = scheme_gain(config)
    return _report(
        model, role, scheme.name, resolved, seed, written, numel, skipped, plan.protected
    )


def _refuse_unbuildable(model: nn.Module) -> None:
    if isinstance(model, nn.parallel.DistributedDataParallel) or hasattr(
        model, "_fsdp_wrapped_module"
    ):
        raise ValueError("initialize_weights runs on the bare module, before any parallel wrap")
    reason = unhashable_reason(model)
    if reason is not None:
        raise RuntimeError(f"cannot initialise: {reason}; it has no materialised value")
    for name, module in model.named_modules():
        lazy = lazy_layer_reason(module)
        if lazy is not None:
            raise ValueError(
                f"{type(module).__name__} at {name or '<root>'!r} builds layers after "
                f"construction ({lazy}); the scheme would not reach them. Set "
                "model.initialization.scheme: default."
            )


def _draw_weights(
    item: Planned, scheme: InitScheme, config: InitializationConfigSchema, gen: torch.Generator
) -> None:
    bufs = [torch.empty(w.shape, dtype=torch.float32) for w in item.weights]
    if item.target.complex_pair and len(bufs) == 2:
        if scheme.complex_pair is not None:
            scheme.complex_pair(bufs[0], bufs[1], config, gen)
        else:
            for buf in bufs:
                scheme.real(buf, config, gen)  # type: ignore[misc]  # real is set for non-default
                buf.mul_(1.0 / math.sqrt(2.0))
    else:
        for buf in bufs:
            scheme.real(buf, config, gen)  # type: ignore[misc]  # real is set for non-default
    for weight, buf in zip(item.weights, bufs, strict=True):
        weight.copy_(buf)


def _report(
    model: nn.Module,
    role: str,
    scheme: str,
    resolved: dict,
    stream_seed: int | None,
    written: dict[str, int],
    numel: int,
    skipped: dict[str, tuple[str, ...]],
    protected: dict[str, str],
) -> InitializationReport:
    unhashed = unhashable_reason(model)
    report = InitializationReport(
        role=role,
        scheme=scheme,
        resolved=resolved,
        stream_seed=stream_seed,
        reinitialised=dict(written),
        reinitialised_numel=numel,
        skipped=skipped,
        protected=protected,
        initial_weights_sha256=None if unhashed else initial_weights_sha256(model),
        unhashed_reason=unhashed,
    )
    logger.info(
        "model.initialization: scheme=%s re-initialised %d tensors (%d elements) %s; "
        "skipped %s; initial weights sha256 %s",
        scheme,
        sum(written.values()),
        numel,
        dict(written),
        {k: len(v) for k, v in skipped.items()},
        report.initial_weights_sha256 or f"none ({unhashed})",
    )
    return report
