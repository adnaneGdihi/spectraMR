"""The DeepSpeed checkpoint adapter: sharded tag directories for resume.

Duck-typed on ``save_checkpoint`` so this module never imports deepspeed and stays
importable, and testable, on a host without the extra.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spectramr.infrastructure.distributed.checkpoint_adapters import (
    _NOTHING_LOADED,
    NativeLoadResult,
)
from spectramr.infrastructure.distributed.deepspeed_backend.flat_order import (
    FLAT_ORDER_KEY,
    check_flat_order,
    flat_order_digest,
)
from spectramr.infrastructure.distributed.state_io import PassthroughStateIO

logger = logging.getLogger(__name__)

__all__ = ["DEEPSPEED_TAG_PREFIX", "DeepSpeedCheckpointAdapter"]

#: Subdirectory name for DeepSpeed's sharded tag directories.
DEEPSPEED_TAG_PREFIX = "deepspeed"


class DeepSpeedCheckpointAdapter:
    """A sharded tag directory for resume; gathered weights for the RunState file beside it.

    ``engine.save_checkpoint`` writes per-rank ZeRO shards, the only thing that can
    restore optimizer state at stage 2/3. Every other reader opens the RunState file,
    whose models :meth:`full_model_state` gathered, so no second weights file is written.
    """

    name = "deepspeed"
    #: save_checkpoint/load_checkpoint are collective.
    requires_all_ranks = True
    writes_native_artifact = True
    #: Models the engine does not own (a plain discriminator) go through the
    #: generic payload, so they read and restore like any unwrapped module.
    state_io = PassthroughStateIO()

    def full_model_state(self, model: Any) -> dict[str, Any]:
        """Gathered weights for every capture, so a step or best file loads without DeepSpeed.

        At ZeRO-3 the unwrapped module holds partitions, so the 16-bit consolidation runs on
        every rank (it is collective) and only rank 0 receives the dict. Below stage 3 every
        rank holds whole parameters and the passthrough read is complete.
        """
        partitioned = getattr(model, "zero_optimization_partition_weights", None)
        if callable(partitioned) and partitioned():
            return model._zero3_consolidated_16bit_state_dict() or {}
        return self.state_io.model_state(model)

    def engine_owned_keys(self, models: Mapping[str, Any]) -> frozenset[str]:
        """The engines' keys: their ZeRO optimizer and scheduler are saved in the tag directory.

        The ZeRO optimizer's ``state_dict()`` holds DeepSpeed's ``LossScaler`` object, which
        no checkpoint codec stores, and it is sharded per rank anyway.
        """
        return frozenset(self._engines(models))

    def ema_is_whole(self, models: Mapping[str, Any]) -> bool:
        """Whether the EMA shadow is whole-parameter: true only when every engine is at ZeRO <= 2.

        At stage 3 the shadow is built from local partitions, so a strict load of it into
        the full model raises. An engine that cannot report its stage is treated as
        partitioned rather than assumed whole.
        """
        for engine in self._engines(models).values():
            stage = getattr(engine, "zero_optimization_stage", None)
            if not callable(stage) or stage() > 2:
                logger.warning(
                    "[DeepSpeed] the EMA shadow is partitioned, not whole-parameter: the "
                    "engine is at ZeRO stage 3 or does not report its stage."
                )
                return False
        return True

    @staticmethod
    def _engines(models: Mapping[str, Any]) -> dict[str, Any]:
        """The values that are DeepSpeed engines, by model key.

        Duck-typed on ``save_checkpoint`` rather than ``isinstance`` so this
        module never imports deepspeed -- keeping it importable, and testable,
        on a host without the extra.
        """
        return {
            key: model
            for key, model in models.items()
            if model is not None and hasattr(model, "save_checkpoint")
        }

    @staticmethod
    def _tag_root(checkpoint_dir: Path, key: str) -> Path:
        return checkpoint_dir / DEEPSPEED_TAG_PREFIX / key

    def native_tag_roots(
        self, *, models: Mapping[str, Any], checkpoint_dir: Path
    ) -> tuple[Path, ...]:
        return tuple(self._tag_root(checkpoint_dir, key) for key in self._engines(models))

    def save_native(
        self,
        *,
        models: Mapping[str, Any],
        checkpoint_dir: Path,
        tag: str,
        client_state: Mapping[str, Any],
    ) -> Path | None:
        engines = self._engines(models)
        if not engines:
            return None

        for key, engine in engines.items():
            # COLLECTIVE: every rank calls, DeepSpeed decides who writes what. It ends in
            # a barrier, so on return every rank's shards of this tag have landed.
            state = dict(client_state)
            digest = flat_order_digest(engine)
            if digest is not None:
                state[FLAT_ORDER_KEY] = digest
            engine.save_checkpoint(str(self._tag_root(checkpoint_dir, key)), tag=tag, client_state=state)
        logger.info(
            "[DeepSpeed] wrote sharded checkpoint tag %r under %s",
            tag,
            checkpoint_dir / DEEPSPEED_TAG_PREFIX,
        )
        return None

    def load_native(
        self,
        *,
        models: Mapping[str, Any],
        checkpoint_dir: Path,
        tag: str,
        optimizer: bool = True,
        scheduler: bool = True,
        module_only: bool = False,
    ) -> NativeLoadResult:
        engines = self._engines(models)
        if not engines:
            return _NOTHING_LOADED
        client_state: dict[str, Any] = {}
        for key, engine in engines.items():
            tag_root = self._tag_root(checkpoint_dir, key)
            # COLLECTIVE, same as the save side.
            load_path, state = engine.load_checkpoint(
                str(tag_root),
                tag=tag,
                load_optimizer_states=optimizer,
                load_lr_scheduler_states=scheduler,
                load_module_only=module_only,
            )
            if load_path is None:
                # DeepSpeed reports a miss by RETURNING (None, None), not by
                # raising. Swallowing that yields an empty dict indistinguishable
                # from "loaded, but this tag carried no client state" -- and the
                # caller's next move is to treat the sharded load as authoritative
                # and stop parsing the file beside it. The run would then report a
                # successful restore while still holding the weights it started
                # with, which is the silent-fallback shape non-negotiable 3 exists
                # to prevent.
                raise FileNotFoundError(
                    f"[{self.name}] no checkpoint for tag {tag!r} under "
                    f"{tag_root}. engine.load_checkpoint returned no path, "
                    "which is how DeepSpeed reports a missing or incomplete tag "
                    "directory."
                )
            state = dict(state or {})
            recorded = state.pop(FLAT_ORDER_KEY, None)
            # Only the optimizer load reads the flat fp32 partition; module weights load by name.
            if optimizer and not module_only:
                check_flat_order(engine, recorded, where=f"{tag_root}/{tag}")
            client_state.update(state)
        return NativeLoadResult(client_state, frozenset(engines))
