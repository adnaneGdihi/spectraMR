"""Run-scoped state of the image-capture seam: consecutive-miss counters keyed by strategy."""

import logging
import weakref
from typing import Any

from spectramr.core.metrics.output_sanity import measure_output_sanity

#: Consecutive image-less validation passes before the per-pass WARNING is escalated
#: to an ERROR. One miss is a fluke (an odd batch, an early-terminated pass); three in
#: a row is a broken capture seam that will otherwise ship an image-less run marked OK.
_VISUAL_CAPTURE_MISS_LIMIT = 3

logger = logging.getLogger(__name__)


#: Run-scoped state for the image-capture seam, keyed by the strategy instance.
#:
#: Not stored on ``pipeline``: ``TrainingEnvironment`` is a frozen dataclass, so an
#: assignment there raises inside the very branch meant to report the miss.
#:
#: The state has to outlive a single ``_run_validation`` call (a *consecutive*
#: miss count is the whole point), so it needs a carrier that lives for the run.
#: The strategy is that carrier: mutable, one per run, and already passed to
#: every site that touches these counters. A ``WeakKeyDictionary`` keeps this
#: module from pinning strategies alive after their run ends.
_VISUAL_CAPTURE_STATE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _visual_capture_state(owner: Any) -> dict[str, Any]:
    """Mutable per-run scratch space for the image-capture seam.

    Falls back to a strongly-held entry keyed by ``id`` for an owner that cannot
    be weak-referenced. That fallback deliberately still ACCUMULATES rather than
    handing back a fresh dict: a counter that silently resets every call would
    leave the escalation permanently unreachable, which is pitfall #9 wearing the
    costume of the guard it disables.
    """
    try:
        return _VISUAL_CAPTURE_STATE.setdefault(owner, {})
    except TypeError:
        return _VISUAL_CAPTURE_STATE_BY_ID.setdefault(id(owner), {})


#: Fallback store for non-weak-referenceable owners; see ``_visual_capture_state``.
_VISUAL_CAPTURE_STATE_BY_ID: dict[int, dict[str, Any]] = {}


#: Consecutive degenerate validation outputs before the per-pass WARNING is escalated
#: to an ERROR. Mirrors the image-capture limit above: a single pass can catch a model
#: mid-transient, but a sustained run of them means the arm is producing pictures of
#: nothing while its loss curve stays finite and its SSIM stays plausible.
_OUTPUT_SANITY_MISS_LIMIT = 3


def escalate_capture_misses(strategy, logging_service, capture_images, visual_samples):
    # Surface silent skips (non-negotiable 3). If we wanted to capture
    # but visual_samples never landed (validation step ran but no
    # batch produced usable input/target/preds), the run looks
    # green even though metrics/fake_images stays empty. Log a
    # WARNING so the smoke-test post-mortem can spot the regression
    # instead of silently shipping image-less runs.
    if capture_images and not visual_samples and logging_service is not None:
        logging_service.log_warning(
            "[ImageLogging] visual_samples was never captured during this "
            "validation pass — validation images will NOT be saved. "
            "Likely causes: (a) val loop terminated before any batch "
            "produced both input and target tensors, (b) strategy."
            "_validation_forward returned None, or (c) val_batch had a "
            "shape that _unpack_batch didn't recognise. Inspect val_batch "
            "structure and the strategy's _validation_forward."
        )
        # A single miss can be a fluke; a run of them is a broken seam that the
        # per-pass WARNING alone will not surface — `ablate_cocycle` logged 49 of
        # these across an 8-hour run, saved zero images, and still reported
        # status OK because the crash detectors key on the training loss
        # (pitfall #10 at the artefact layer). Escalate once the miss is
        # persistent so the log carries a greppable ERROR.
        _state = _visual_capture_state(strategy)
        _misses = _state.get("misses", 0) + 1
        _state["misses"] = _misses
        if _misses == _VISUAL_CAPTURE_MISS_LIMIT:
            _cause = _state.get("last_error")
            logging_service.log_error(
                f"[ImageLogging] {_misses} consecutive validation passes saved NO "
                "image. This run is producing metrics without pictures — its "
                "contact sheet will show a PREVIOUS run. Last capture error: "
                f"{_cause or 'none recorded (preds were None, not raised)'}. "
                "If that is a missing keyword-only argument, the strategy lacks "
                "`_validation_forward` and fell through to the unconditional "
                "`generator(input_batch)` fallback — implement it (see "
                "CrossFieldTranslationStrategy / FieldCocycleTranslationStrategy). "
                "If it names a missing mask, measurement or coil maps, the forward "
                "needs the batch's own context: give the strategy a "
                "`validation_batch_context` (reconstruction strategies set "
                "`validates_on_batch_context = True`)."
            )
    elif capture_images and visual_samples:
        _visual_capture_state(strategy)["misses"] = 0
        # We have pictures — now ask whether they are pictures of anything.
        # SSIM/PSNR grade agreement with the reference and cannot answer this:
        # b33_field_bridge posted the cohort's BEST correlation (+0.91) while
        # rendering grey speckle everywhere the reference is air. Nothing in the
        # run noticed, because the loss stayed finite and falling (pitfall #20).
        _sanity = None
        try:
            _sanity = measure_output_sanity(visual_samples[0], visual_samples[1])
        except Exception as _ose:  # never let a diagnostic abort validation
            logger.debug("[OutputSanity] check skipped: %s", _ose)
        if _sanity is not None and _sanity.is_degenerate and logging_service:
            logging_service.log_warning(
                f"[OutputSanity] validation output looks degenerate "
                f"({_sanity.verdict}): {_sanity.detail}"
            )
            _sanity_state = _visual_capture_state(strategy)
            _bad = _sanity_state.get("sanity_misses", 0) + 1
            _sanity_state["sanity_misses"] = _bad
            if _bad == _OUTPUT_SANITY_MISS_LIMIT:
                logging_service.log_error(
                    f"[OutputSanity] {_bad} consecutive validation passes produced "
                    f"a degenerate output ({_sanity.verdict}). This run is still "
                    "reporting metrics, but its images are not usable "
                    "reconstructions — check for a reverse chain that never "
                    "reaches t=0, a collapsed posterior, or off-scale guidance "
                    "before trusting its SSIM/PSNR. Measured: "
                    f"{_sanity.detail}"
                )
        elif _sanity is not None and not _sanity.is_degenerate:
            _visual_capture_state(strategy)["sanity_misses"] = 0
