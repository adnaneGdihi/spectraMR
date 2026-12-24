"""DataLoader block and the prefetch-factor rule."""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

#: Every phase-9 sub-block. ``forbid`` even though the parent ``data:`` block is
#: ``ignore``: a new block has no legacy corpus to protect, and `ignore` is
#: precisely what let keys disappear silently (#550).
_DATA_SUBBLOCK = ConfigDict(extra="forbid", frozen=True)


#: ``data.loader.prefetch_factor`` value that defers to the route's own default
#: (resolved in ``data/plane_spec/prefetch_policy.py``).
PREFETCH_AUTO: Final = "auto"


def validate_prefetch_factor(value: object) -> int | str:
    """The one rule for ``prefetch_factor``: ``"auto"`` or an int >= 1, else raise.

    Shared by the schema field, the resolver and the queue config so a config that
    bypasses the schema meets the same check. ``bool`` is rejected because ``True``
    is an ``int`` and would read as 1.
    """
    if isinstance(value, str) and value == PREFETCH_AUTO:
        return PREFETCH_AUTO
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"prefetch_factor must be {PREFETCH_AUTO!r} or an integer >= 1, "
            f"got {value!r} ({type(value).__name__})."
        )
    if value < 1:
        raise ValueError(f"prefetch_factor must be >= 1, got {value}.")
    return value


#: Batches copied ahead on a CUDA device when ``device_prefetch`` is not set. A run on another
#: device resolves an unset knob to 0 (``device_feed.resolve_feed_depth``); a set one is kept.
DEFAULT_DEVICE_PREFETCH = 2


def validate_device_prefetch(value: object) -> int:
    """``data.loader.device_prefetch``: an int >= 0; ``bool`` is rejected (``True`` is an ``int``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"device_prefetch must be an integer >= 0, got {value!r} ({type(value).__name__})."
        )
    if value < 0:
        raise ValueError(f"device_prefetch must be >= 0, got {value}.")
    return value


class DataLoaderConfigSchema(BaseModel):
    """How samples are batched and moved to the device.

    Purely mechanical: nothing here changes what the model sees, only how fast
    it arrives. ``max_prefetch`` folds into ``prefetch_factor`` through a rename
    record, so the fixer and the shim read one table.

    ``use_async_dataloader`` is not here: nothing read it, so it was removed
    (``removals_records_data_physics``); async prefetch is ``prefetch_factor``.
    """

    model_config = _DATA_SUBBLOCK

    batch_size: int = Field(default=4, gt=0)

    num_workers: int = Field(
        default=4,
        ge=0,
        description=(
            "Loader threads of the training process. They read and transform without the "
            "GIL, and the clamp lowers the count to the rank's cores minus "
            "``reserved_cores``. ``run_summary.json`` records the cores they used "
            "(``cpu_profile``); a GPU-bound arm often needs one or two. Host memory grows by "
            "``num_workers x prefetch_factor`` decoded batches or subjects. "
            "Note this multiplies the per-worker caches declared elsewhere, e.g. "
            "``mrixfields.max_resident_volumes``."
        ),
    )

    reserved_cores: int = Field(
        default=2,
        ge=0,
        description=(
            "Cores per rank withheld from the worker clamp for the main training "
            "process and its pin-memory / TensorBoard / writer threads (the nodes have "
            "no SMT, so those threads otherwise contend with the decoders). The clamp "
            "ceiling becomes max(1, cpus_per_rank - reserved_cores); it never raises "
            "num_workers. It reserves nothing itself and has no effect when num_workers "
            "is 0 or the node's CPU count cannot be determined."
        ),
    )

    persistent_workers: bool = Field(
        default=True,
        description=(
            "Validated and stamped into provenance. Loader workers are threads of the "
            "training process, so there is nothing to respawn between epochs. "
            "The director forces it off for any loader whose clamped worker count is 0."
        ),
    )

    prefetch_factor: Literal["auto"] | int = Field(
        default=PREFETCH_AUTO,
        description=(
            "Batches (plain DataLoader route) or subjects (patch-queue route) each worker "
            "loads ahead. 'auto' is 2 on the plain route and, on the queue route, one queue "
            "refill: ceil(ceil(queue_length / samples_per_volume) / num_workers), floored at "
            "2, so the next refill's subjects load while the current patches train (#2673). "
            "An int >= 1 applies to that route's loader; on the queue route host RAM grows "
            "by (prefetch - 2) x num_workers whole subjects over the old default. The "
            "validation loader is always plain. Unread when num_workers is 0."
        ),
    )

    @field_validator("prefetch_factor", mode="before")
    @classmethod
    def _check_prefetch_factor(cls, value: object) -> int | str:
        return validate_prefetch_factor(value)

    device_prefetch: int = Field(
        default=DEFAULT_DEVICE_PREFETCH,
        description=(
            "Training batches whose host-to-device copy is issued ahead of the step on a side "
            "CUDA stream (default 2); device memory grows by that many batches, and each queued "
            "batch stays on the device through a validation pass. 0 copies each batch on the "
            "compute stream as it is drawn. Left unset on a CPU or other non-CUDA device it "
            "resolves to 0, logged and stamped in run_summary.json; a value > 0 set there "
            "raises. Validation has its own knob, `validation.loader.device_prefetch`."
        ),
    )

    @field_validator("device_prefetch", mode="before")
    @classmethod
    def _check_device_prefetch(cls, value: object) -> int:
        return validate_device_prefetch(value)

    multiprocessing_context: Literal["fork", "forkserver", "spawn"] = Field(
        default="forkserver",
        description=(
            "Validated and stamped as not applicable: loader workers are threads of the "
            "training process, so no worker process is started."
        ),
    )

    worker_timeout_s: float = Field(
        default=1800.0,
        ge=0,
        description=(
            "Validated and stamped as not applicable: no loader applies a stall timeout. A "
            "starved run is reported by ``loader_wait`` and ``cpu_profile`` instead."
        ),
    )

    worker_affinity: Literal["none", "gpu_local"] = Field(
        default="none",
        description=(
            "``gpu_local`` pins each loader thread to the CPUs local to the run's GPU (the "
            "same NUMA node, from ``spectramr_io.gpu_local_cpus``), stamped as "
            "``worker_affinity_cpus`` in the worker decisions. It raises on a CPU run or "
            "a host with no accelerator instead of doing nothing. ``none`` (default) leaves "
            "placement to the scheduler. Unread without workers."
        ),
    )

    pin_memory: bool = True
