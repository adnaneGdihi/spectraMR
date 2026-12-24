"""Parallel-strategy and compile-placement resolution for the training environment director.

Split out of :mod:`spectramr.infrastructure.training.builders.director`; the mixin reads
``self._config`` and ``self._device``, which the director sets.
"""

import logging

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.distributed.strategy_compat import check_strategy_for_parallel
from spectramr.infrastructure.distributed.strategy_registry import (
    ParallelContext,
    resolve_parallel_strategy,
)

from .compile_placement import resolve_compile_placement

logger = logging.getLogger(__name__)


class ParallelResolutionMixin:
    """Resolves the parallel plugin, its mesh and the compile placement from ``self._config``."""

    def _resolve_parallel(self):
        """Resolve the strategy plugin and its context, or ``(None, None)``.

        ``None`` for single-process so the two hook sites stay no-ops rather than
        paying for a plugin that does nothing -- and so an arm with no
        ``parallel:`` block behaves exactly as it did before this existed.
        """
        parallel = getattr(self._config, "parallel", None)
        if parallel is None or parallel.strategy == "none":
            return None, None
        plugin = resolve_parallel_strategy(parallel.strategy)
        ctx = ParallelContext(
            config=self._config,
            device=self._device,
            parallel=parallel,
            mesh=self._build_mesh(parallel),
        )
        logger.info("[Parallel] strategy=%s", plugin.name)
        return plugin, ctx

    def _build_mesh(self, parallel):
        """The run's one DeviceMesh, built on every rank before any wrap.

        Only ``ddp`` and ``fsdp`` have a mesh to split. Without an initialised process
        group the plugin raises its own launch error, so there is nothing to build.
        """
        import torch.distributed as dist

        if parallel.strategy not in ("ddp", "fsdp"):
            return None
        if not (dist.is_available() and dist.is_initialized()):
            return None
        from spectramr.infrastructure.distributed.mesh import build_parallel_mesh

        return build_parallel_mesh(parallel, device_type=self._device.type)

    def _enforce_parallel_compat(self) -> None:
        """Refuse a strategy x parallel backend the strategy has not declared.

        Runs before any model is built, like the compile placement, so a
        combination that would silently diverge or read shards fails on the
        login node rather than at the first step on a GPU. A strategy that cannot
        be resolved here is left to ``create_strategy``, which raises the real
        error; the gate has nothing to judge without a class.
        """
        parallel = getattr(self._config, "parallel", None)
        if parallel is None or parallel.strategy == "none":
            return
        from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

        try:
            strategy_cls = TrainingStrategyFactory().get_strategy_class(self._config)
        except ConfigurationError:
            return
        verdict = check_strategy_for_parallel(self._config, strategy_cls)
        if verdict.refused:
            raise RuntimeError(verdict.message)
        if verdict.undeclared:
            logger.info("[Parallel] %s", verdict.message)

    def _resolve_compile_placement(self):
        """Where compilation goes for this arm's declared strategy.

        Reads ``parallel.strategy`` and, for DeepSpeed, ``zero_stage`` -- the
        placement depends on the stage, so it cannot be a class attribute on the
        plugin.
        """
        parallel = getattr(self._config, "parallel", None)
        deepspeed = getattr(parallel, "deepspeed", None)
        return resolve_compile_placement(
            getattr(parallel, "strategy", None),
            zero_stage=getattr(deepspeed, "zero_stage", None),
        )
