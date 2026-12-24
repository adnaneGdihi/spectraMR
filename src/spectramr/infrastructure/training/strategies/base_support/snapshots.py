"""Debug-snapshot views, provenance and source scoping; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, final

from spectramr.core import snapshot_trace

if TYPE_CHECKING:
    from spectramr.core.snapshot_trace import ChannelSegment

logger = logging.getLogger(__name__)


def _snapshot_views(self, names: Any, **kwargs: Any) -> dict[str, Any]:
    """Rendering views for ``names`` under this run's domain facts (see ``ViewPolicy``)."""
    if self._snapshot_view_policy is None:
        from spectramr.infrastructure.training.snapshot.policy import ViewPolicy

        self._snapshot_view_policy = ViewPolicy.from_config(self.config)
    return self._snapshot_view_policy.views(names, **kwargs)


@final
def save_debug_snapshot(
    self,
    tensors: dict[str, Any],
    *,
    tag: str = "train_step",
    extra: dict[str, Any] | Callable[[], dict[str, Any]] | None = None,
    in_kspace_keys: set[str] | None = None,
    log_scaled_keys: set[str] | Callable[[], set[str]] | None = None,
    channel_segments: Mapping[str, Sequence[ChannelSegment]] | None = None,
    domain_exact: bool = False,
) -> None:
    """Record named intermediates as one ``strategy/<tag>`` stage of the active snapshot.

    A no-op on every step the snapshot schedule did not select; the session owns
    the step, and the forward hooks record the model input.
    """
    if not snapshot_trace.is_active():
        return
    if callable(log_scaled_keys):
        log_scaled_keys = log_scaled_keys()
    views = self._snapshot_views(
        tensors,
        in_kspace_keys=in_kspace_keys,
        log_scaled_keys=log_scaled_keys,
        segments=channel_segments,
        domain_exact=domain_exact,
    )
    snapshot_trace.record(
        "strategy", tag, tensors, views=views, extra={"extra": extra} if callable(extra) else extra
    )


def _prepared_image_keys(self) -> set[str]:
    """``{"input_prepared"}`` when preparation converted the input to image domain.

    A k-space loader makes ``input_prepared`` canonical k-space, but an image-domain
    model receives the IFFT'd batch; IFFT'ing it again renders a black spectrum. The
    declared model domain is not that evidence: real-stacked k-space the preparation
    left untouched is still k-space. A ``pre_model`` adapter may change the domain
    again, so then nothing is claimed.
    """
    if (getattr(self, "adapter_chains", None) or {}).get("pre_model"):
        return set()
    return {"input_prepared"} if self._input_converted_to_image else set()


def _snapshot_context(self) -> dict[str, Any]:
    """Strategy knobs stamped into every snapshot manifest; subclasses extend it."""
    penalty = getattr(self, "_parameter_penalty", None)
    return {} if penalty is None else {"fine_tune_anchor": dict(penalty.provenance)}


def _snapshot_mask_pattern(self) -> str | None:
    """The pattern this strategy passes on each mask call, for the provenance.

    ``None`` means its ``mask_generator`` masks with its own default; a
    strategy that names the pattern per call overrides this.
    """
    return None


def _snapshot_provenance(self, source: str = "train") -> dict[str, Any] | None:
    """Build the data-provenance record once PER SOURCE and reuse it.

    Cached because the walk touches the dataset wrapper chain and the
    module tree, and snapshots fire inside the training step -- non-
    negotiable 9 forbids paying that per step. Nothing it reads changes
    after the environment is built.

    Keyed on ``source``, and the loader is looked up under the SAME key.
    A single train-built record reused for every snapshot is what the
    ``source`` field exists to prevent: train and val are built by
    *different* ``tio.Compose`` objects, so a val snapshot carrying the
    train chain asserts augmentation that never touched the batch.

    The cache stores failures too (as ``None``), via a sentinel rather
    than ``getattr(..., None)``. Treating "built and failed" as "not built
    yet" re-ran the whole dataset/model walk on every subsequent snapshot
    -- the exact per-step cost the cache exists to avoid.
    """
    cache = self.__dict__.setdefault("_snapshot_provenance_cache", {})
    if source in cache:
        return cache[source]
    try:
        from spectramr.infrastructure.training.snapshot_provenance import (
            build_snapshot_provenance,
        )

        loaders = getattr(self.env, "data_loaders", None)
        loader = loaders.get(source) if isinstance(loaders, dict) else None
        record = build_snapshot_provenance(
            self.config,
            dataset=getattr(loader, "dataset", None),
            model=getattr(self.env, "generator", None),
            source=source,
            mask_generator=getattr(self, "mask_generator", None),
            mask_pattern=self._snapshot_mask_pattern(),
        )
    except Exception as exc:
        logger.debug("snapshot provenance unavailable (source=%s): %s", source, exc)
        record = None
    cache[source] = record
    return record


@contextmanager
def snapshot_source(self, source: str) -> Iterator[None]:
    """Declare which split the snapshots written in this block belong to.

    Validation paths that reach a snapshot emitter must wrap the call, or
    the record claims the training data chain. ``virtual_fiducial``'s
    ``validation_step`` calls ``_compute_losses_impl`` directly, and that
    impl emits ``vf_twin`` -- so without this the val snapshot inherits the
    train ``Compose``.

    Restores the previous value rather than resetting to ``"train"``, so
    nesting cannot silently relabel an outer block.
    """
    previous = self._snapshot_phase
    self._snapshot_phase = source
    try:
        yield
    finally:
        self._snapshot_phase = previous


@contextmanager
def _capture_model_output(self, *, module: Any = None, **_unused: Any) -> Iterator[None]:
    """Hook a strategy-owned ``module`` the environment does not hold.

    The session hooks every ``env.models`` entry; cut, cyclegan and stargan_v2
    build their own generator when the env-built one is the wrong type, and
    register it here so its calls are recorded too.
    """
    if module is not None and self.snapshot_session is not None:
        self.snapshot_session.hooks.attach(type(module).__name__, module)
    yield
