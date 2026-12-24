"""Bottleneck embeddings at validation (``logging.diagnostics.embeddings``, opt-in).

A forward hook sits on the generator's declared bottleneck only while the strategy's
``validation_step`` runs, so the visual-capture forward, the validation twin and the
``HeldOutPass`` levels never reach it. Every call is pooled to ``[rows, F]`` on the
device inside the hook (no reference to the activation outlives the call), un-folded
when the model declared a batch fold, and counted. A row per sample is then taken from:

* a chunked call (``sample_reverse_path``, ``forward_in_chunks``): the last call of each
  chunk (for the sampler, that chunk's final reverse step), concatenated in loader order;
* otherwise: the last call.

Calls inside ``scored_reconstruction`` (the reconstruction validation scores) take
precedence over any the step makes afterwards (residual members, a second repetition).
A cascading validation scores one block per rung, held-out accelerations included,
inside one ``validation_step``; only the pinned in-distribution rung is kept
(``embedding_rung``), and its R comes from that rung's mask, not the loader's.

A pass crosses to the host once and lands as ``analysis/embeddings/{split}_iter{N:08d}.npz``.
Main rank only. Anything that cannot be resolved to one row per sample disables the
capture for the run, logged at ERROR and recorded in ``status.json``.
"""

from __future__ import annotations

import json
import logging
import weakref
from pathlib import Path
from typing import Any

from spectramr.infrastructure.training.embedding_pass import EmbeddingPass
from spectramr.infrastructure.training.embedding_pooling import declared_bottleneck
from spectramr.infrastructure.training.embedding_rung import SEMANTICS, pinned_rung
from spectramr.infrastructure.training.sampler_sweep import sweep_point_in_force

logger = logging.getLogger(__name__)

__all__ = ["BottleneckEmbeddings", "EmbeddingPass", "embeddings_for"]

_BY_STRATEGY: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_BY_ID: dict[int, Any] = {}


class BottleneckEmbeddings:
    """Run-scoped state: the declared bottleneck, the pass counter and a disable reason."""

    def __init__(self, cfg: Any, run_dir: Path, generator: Any, config: Any = None) -> None:
        self.cfg = cfg
        self.out_dir = Path(run_dir) / "analysis" / "embeddings"
        self.arm = Path(run_dir).name
        self.generator = generator
        _, self.module_path, self.layout = declared_bottleneck(generator)
        self.pinned_rung, self.rung_rule = pinned_rung(config, cfg.cascade_rung)
        self.disabled_reason: str | None = None
        self._val_passes = 0
        self._written: list[str] = []

    @classmethod
    def from_config(
        cls, config: Any, run_dir: Any, generator: Any, *, is_main: bool
    ) -> BottleneckEmbeddings | None:
        """None when disabled or off the main rank; raises on an undeclared model (every rank)."""
        cfg = config.logging.diagnostics.embeddings
        if cfg.enabled is not True:
            return None
        if generator is None:
            raise RuntimeError(
                "logging.diagnostics.embeddings is enabled but no generator was built"
            )
        declared_bottleneck(generator)
        pinned_rung(config, cfg.cascade_rung)
        if not is_main or not run_dir:
            return None
        return cls(cfg, Path(run_dir), generator, config)

    def begin_pass(
        self, split: str, iteration: int, strategy: Any = None
    ) -> EmbeddingPass | None:
        """The capture for this pass, or None when it is skipped or the capture is disabled.

        A sampler-sweep point is never captured: it would overwrite the headline test file.
        """
        if self.disabled_reason is not None or sweep_point_in_force(strategy):
            return None
        if split != "test":
            index = self._val_passes
            self._val_passes += 1
            if index % self.cfg.every_n_passes:
                return None
        # Re-resolved per pass: a strategy may swap the backbone after construction.
        module, self.module_path, self.layout = declared_bottleneck(self.generator)
        return EmbeddingPass(self, module, split, int(iteration))

    def disable(self, reason: str) -> None:
        """Stop capturing for the rest of the run; the reason lands in ``status.json``."""
        self.disabled_reason = reason
        logger.error("[Embeddings] capture disabled for this run: %s", reason)
        self._write_status()

    def record_written(self, name: str) -> None:
        self._written.append(name)
        self._write_status()

    def _write_status(self) -> None:
        import torch.distributed as dist

        self.out_dir.mkdir(parents=True, exist_ok=True)
        status = {
            "declared": self.cfg.model_dump(mode="json"),
            "module_path": self.module_path,
            "layout": self.layout,
            "pinned_rung": self.pinned_rung,
            "rung_rule": self.rung_rule,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            **SEMANTICS,
            "disabled_reason": self.disabled_reason,
            "written": self._written,
        }
        (self.out_dir / "status.json").write_text(json.dumps(status, indent=2))


def embeddings_for(strategy: Any, pipeline: Any, run_dir: Any) -> BottleneckEmbeddings | None:
    """The run's capture, built once per strategy (the run-scoped carrier) and then reused."""
    try:
        store: Any = _BY_STRATEGY
        weakref.ref(strategy)
        key: Any = strategy
    except TypeError:
        # Not weak-referenceable (a namespace stand-in): held by id, strongly.
        store, key = _BY_ID, id(strategy)
    if key in store:
        return store[key]
    from spectramr.infrastructure.distributed.distributed_training import RankUtility

    capture = BottleneckEmbeddings.from_config(
        pipeline.config,
        run_dir,
        pipeline.models.get("generator"),
        is_main=RankUtility.is_main_rank(),
    )
    store[key] = capture
    return capture
