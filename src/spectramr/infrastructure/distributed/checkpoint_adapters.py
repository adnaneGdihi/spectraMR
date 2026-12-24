"""How each parallel strategy wants its checkpoints written.

Three facts differ per strategy, and getting any of them wrong is silent:

1. **Who calls.** FSDP's ``state_dict()`` and DeepSpeed's ``save_checkpoint()``
   are *collectives*. The training loop gates every checkpoint on
   ``RankUtility.is_main_rank()``, so rank 0 would enter an all-gather that
   ranks 1..N never enter: the job HANGS with no error and no log line, and
   SLURM eventually kills it at walltime. That is the most expensive possible
   failure mode -- far worse than a crash -- which is why
   :attr:`requires_all_ranks` exists and why the loop derives ONE predicate
   from it rather than editing each call site.

2. **What ``state_dict()`` returns.** Under FSDP the default is the local
   *shard*. Saving that produces a file with the right key names, the right
   dtypes, and 1/N of the values -- so it loads into a bare model without
   complaint and reconstructs a model that was never trained.

3. **What the artifact IS.** DeepSpeed writes a tag directory of per-rank
   shards. Resume reads it; every other reader opens the RunState file beside it,
   whose models ``full_model_state`` gathered.

``rank0_only=True`` controls who *receives* the gathered tensors, never who
*participates* -- a distinction that reads as an optimisation and is actually
the deadlock.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple, Protocol, runtime_checkable

from spectramr.infrastructure.distributed.state_io import FSDPStateIO, PassthroughStateIO

__all__ = [
    "DefaultCheckpointAdapter",
    "FSDPCheckpointAdapter",
    "IParallelCheckpointAdapter",
    "NativeLoadResult",
    "resolve_checkpoint_adapter",
]


class NativeLoadResult(NamedTuple):
    """What a strategy-native restore produced, and which models it covered.

    ``client_state`` is ``None`` when nothing was loaded and ``{}`` when the
    tag carried no client state; the two mean opposite things. ``handled`` names
    the model keys whose weights AND optimizer state came from the native
    artifact, so the generic parse must not load them a second time: a ZeRO
    optimizer cannot read the generic dict (#2482), and at world size > 1 the
    writer rank's copy would overwrite every rank's partition (#1309).
    """

    client_state: dict[str, Any] | None
    handled: frozenset[str]


_NOTHING_LOADED = NativeLoadResult(None, frozenset())


@runtime_checkable
class IParallelCheckpointAdapter(Protocol):
    """The checkpoint contract one parallel strategy imposes."""

    name: str

    #: True when save/load must be entered by EVERY rank because the strategy's
    #: state-gathering is collective. The training loop ORs this with
    #: ``is_main_rank()``; the adapter itself decides who touches the disk.
    requires_all_ranks: bool

    #: True when the strategy writes its own artifact and the generic
    #: ``torch.save`` payload would be shard-shaped nonsense.
    writes_native_artifact: bool

    #: Reads and restores model / optimizer state. The one place a strategy's
    #: sharding is allowed to change *how* state is read, so the director never
    #: calls ``state_dict()`` on a model or optimizer itself.
    state_io: PassthroughStateIO

    def full_model_state(self, model: Any) -> dict[str, Any]:
        """The model's WHOLE state dict on the writer rank, ``{}`` elsewhere; collective."""
        ...

    def engine_owned_keys(self, models: Mapping[str, Any]) -> frozenset[str]:
        """Model keys whose optimizer and scheduler state live in the native artifact."""
        ...

    def ema_is_whole(self, models: Mapping[str, Any]) -> bool:
        """Whether the EMA shadow is whole-parameter, so the best checkpoint carries it."""
        ...

    def save_native(
        self,
        *,
        models: Mapping[str, Any],
        checkpoint_dir: Path,
        tag: str,
        client_state: Mapping[str, Any],
    ) -> Path | None:
        """Write the strategy-native artifact. ``None`` = nothing extra to write."""
        ...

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
        """Restore from the strategy-native artifact.

        ``optimizer``/``scheduler`` carry the run's load gates; ``module_only`` restores
        weights alone, for the best-weights restore. Returns the client state and the
        model keys the restore covered.
        """
        ...

    def native_tag_roots(
        self, *, models: Mapping[str, Any], checkpoint_dir: Path
    ) -> tuple[Path, ...]:
        """The directories :meth:`save_native` writes one ``<tag>/`` into per save.

        Retention prunes a tag's directory under each root together with its ``.pt``;
        the adapter owns the layout so the writer and the pruner cannot disagree on it.
        """
        ...


class DefaultCheckpointAdapter:
    """No wrapper, DataParallel, DDP: ``state_dict()`` is already complete.

    DP and DDP replicate rather than shard, so rank 0's copy IS the model.
    Prefix stripping is handled by :mod:`spectramr.core.module_utils` at the
    save site and is not this adapter's concern.
    """

    name = "default"
    requires_all_ranks = False
    writes_native_artifact = False
    state_io = PassthroughStateIO()

    def full_model_state(self, model: Any) -> dict[str, Any]:
        return self.state_io.model_state(model)

    def engine_owned_keys(self, models: Mapping[str, Any]) -> frozenset[str]:
        return frozenset()

    def ema_is_whole(self, models: Mapping[str, Any]) -> bool:
        return True

    def save_native(self, **_kwargs: Any) -> Path | None:
        return None

    def load_native(self, **_kwargs: Any) -> NativeLoadResult:
        return _NOTHING_LOADED

    def native_tag_roots(self, **_kwargs: Any) -> tuple[Path, ...]:
        return ()


class FSDPCheckpointAdapter:
    """Gather the full model and optimizer state on the FSDP root before they are read.

    A shard saved as-is has plausible key names and 1/N of the values, so a bare
    model loads it cleanly at world_size==1 (``no_shard``, a single-GPU debug run)
    and raises a shape error only at world_size>1 -- which is how this class of
    bug survives local testing. :class:`FSDPStateIO` does the gathering
    (``offload_to_cpu``: the gathered dict is the FULL model on one device, on top
    of that rank's shard).
    """

    name = "fsdp"
    #: state_dict() under FSDP all-gathers -- every rank must call it.
    requires_all_ranks = True
    writes_native_artifact = False
    state_io = FSDPStateIO()

    def full_model_state(self, model: Any) -> dict[str, Any]:
        return self.state_io.model_state(model)

    def engine_owned_keys(self, models: Mapping[str, Any]) -> frozenset[str]:
        return frozenset()

    def ema_is_whole(self, models: Mapping[str, Any]) -> bool:
        return True

    def save_native(self, **_kwargs: Any) -> Path | None:
        return None

    def load_native(self, **_kwargs: Any) -> NativeLoadResult:
        return _NOTHING_LOADED

    def native_tag_roots(self, **_kwargs: Any) -> tuple[Path, ...]:
        return ()


def resolve_checkpoint_adapter(parallel: Any) -> IParallelCheckpointAdapter:
    """The adapter carried by a resolved :class:`ParallelRuntime` (or ``None``).

    The *plugin* builds its own adapter during ``adopt`` -- it is the only thing
    that knows how the model was wrapped and what the arm declared -- and this
    just reads it back, defaulting for the single-process and scripting-API
    paths where there is no runtime at all.
    """
    if parallel is None:
        return DefaultCheckpointAdapter()
    adapter = getattr(parallel, "checkpoint_adapter", None)
    if adapter is None:
        return DefaultCheckpointAdapter()
    return adapter
