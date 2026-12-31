"""Which batch fields feed the visual-capture forward."""

import inspect
import logging
import traceback
from typing import Any

import torch

from spectramr.data.batch_types import TrainingBatch
from spectramr.pipelines.training.validation.capture_state import _visual_capture_state

#: Conditioning the field-conditioned strategies read off ``batch_context`` and
#: raise without, which the capture would swallow into a missing image.
_VISUAL_CONTEXT_FIELDS: tuple[str, ...] = (
    "field_strength",
    "field_strength_target",
    "field_strength_t",
    "field_strength_source_t",
    "contrast_id",
    "contrast_idx",  # the M4Raw spelling; a contrast-conditioned forward raises without it
    "sources",
    "source_field_strengths",
    "acquisition_metadata",  # the acquisition prompt of universal_reconstruction
)

logger = logging.getLogger(__name__)


def visual_capture_inputs(
    strategy: Any, input_batch: Any, target_batch: Any, val_batch: Any
) -> tuple[Any, Any, dict[str, Any]]:
    """``(input, target, batch_context)`` the validation image is rendered with.

    A strategy that declares ``validation_batch_context`` renders on exactly what
    its ``validation_step`` graded: the unprepared tensors plus the batch's
    measurement, mask and coil maps. Without the context the EI multi-coil
    operator and SSDU raise, and ``_prepare_validation_data`` would fold a
    multi-coil input across its axes and misalign it from those maps (#2431).
    Every other strategy keeps the prepared tensors and the bare context. The
    tensors and the batch's conditioning fill only what the context leaves unset;
    ``val_batch`` is a ``TrainingBatch`` or a dict, and both expose ``.get``.
    """
    hook = getattr(strategy, "validation_batch_context", None)
    context = hook(input_batch, target_batch, val_batch) if callable(hook) else None
    if context is None:
        context = {"use_dc": False, "measured_kspace": None}
        generator = getattr(getattr(strategy, "env", None), "generator", None)
        # A volume model reads the 5-D batch as it is; the preparation folds depth into the batch.
        takes_volumes = getattr(getattr(generator, "module", generator), "takes_volumes", False) is True
        if hasattr(strategy, "_prepare_validation_data") and not takes_volumes:
            prep = strategy._prepare_validation_data(
                val_batch, input_batch, target_batch, val_batch
            )
            if prep is not None:
                input_batch, target_batch, _ = prep
    context.setdefault("input", input_batch)
    context.setdefault("target", target_batch)
    for key in _VISUAL_CONTEXT_FIELDS:
        value = val_batch.get(key) if hasattr(val_batch, "get") else None
        if value is None and not isinstance(val_batch, dict):
            value = getattr(val_batch, key, None)
        if value is not None:
            context.setdefault(key, value)
    return input_batch, target_batch, context


def capture_visual_samples(
    strategy,
    pipeline,
    val_batch,
    _val_input,
    _val_target,
    _pre_visual_ids,
    _gen_timesteps_cache,
    visual_samples,
):
    input_batch, target_batch = _val_input, _val_target
    if input_batch is not None and target_batch is not None:
        # Skip _unpack_batch — already done above
        pass
    elif hasattr(strategy, "_unpack_batch"):
        unpacked = strategy._unpack_batch(val_batch)
        if isinstance(unpacked, (tuple, list)) and len(unpacked) >= 2:
            input_batch, target_batch = unpacked[0], unpacked[1]
    if input_batch is None or target_batch is None:
        if isinstance(val_batch, TrainingBatch):
            input_batch = val_batch.input
            target_batch = val_batch.target
        elif isinstance(val_batch, dict):
            input_batch = val_batch.get("input")
            target_batch = val_batch.get("target")

    if input_batch is not None and target_batch is not None:
        with torch.no_grad():
            generator = (
                strategy.env.generator
                if hasattr(strategy, "env")
                else pipeline.models.get("generator")
            )
            was_training = generator.training
            generator.eval()
            try:
                input_batch, target_batch, _batch_ctx = visual_capture_inputs(
                    strategy, input_batch, target_batch, val_batch
                )

                def _get_tensor_ref(obj):
                    """Recursively find first tensor in dict/list/tuple."""
                    if isinstance(obj, torch.Tensor):
                        return obj
                    if isinstance(obj, dict):
                        for v in obj.values():
                            ref = _get_tensor_ref(v)
                            if ref is not None:
                                return ref
                    if isinstance(obj, (list, tuple)):
                        for v in obj:
                            ref = _get_tensor_ref(v)
                            if ref is not None:
                                return ref
                    return None

                # Both reassigned by this pass's validation_step: the override
                # below would discard a second forward, so skip it.
                _vp = getattr(strategy, "_last_visual_pred", None)
                _vt = getattr(strategy, "_last_visual_target", None)
                if (
                    _vp is not None
                    and _vt is not None
                    and id(_vp) != _pre_visual_ids[0]
                    and id(_vt) != _pre_visual_ids[1]
                ):
                    preds = None
                # The strategy's own forward, not a raw generator call: it
                # owns the masks, maps and adapters that call would skip.
                elif hasattr(strategy, "_validation_forward"):
                    # Only a validation-mixin strategy has the hook; no other one undersamples.
                    measure = getattr(strategy, "undersampled_input", None)
                    measured = input_batch if measure is None else measure(input_batch, _batch_ctx)
                    preds = strategy._validation_forward(measured, _batch_ctx)
                    # Unpack common return formats
                    if isinstance(preds, (tuple, list)):
                        preds = preds[0]
                    if isinstance(preds, dict):
                        preds = preds.get(
                            "reconstruction",
                            preds.get(
                                "output",
                                next(iter(preds.values()), None),
                            ),
                        )
                else:
                    # Fallback: raw generator call (for strategies
                    # that don't implement _validation_forward)
                    # Provide a zero timestep so diffusion generators
                    # don't emit a "No timesteps provided" warning.
                    _gk = id(generator.forward)
                    _gen_has_timesteps = _gen_timesteps_cache.get(_gk)
                    if _gen_has_timesteps is None:
                        _gen_has_timesteps = (
                            "timesteps" in inspect.signature(generator.forward).parameters
                        )
                        _gen_timesteps_cache[_gk] = _gen_has_timesteps
                    if _gen_has_timesteps:
                        # Safe extraction of batch size and device
                        _ref = _get_tensor_ref(input_batch)
                        _batch_size = _ref.shape[0] if _ref is not None else 1
                        _device = _ref.device if _ref is not None else pipeline.device

                        _t_viz = torch.zeros(
                            _batch_size,
                            device=_device,
                            dtype=torch.long,
                        )
                        preds = generator(input_batch, timesteps=_t_viz)
                    else:
                        preds = generator(input_batch)
            except Exception as _vis_exc:
                logger.warning(
                    "[Visual] Generator/strategy visual sample capture failed: %s\n%s",
                    _vis_exc,
                    traceback.format_exc(),
                )
                # Remember WHY, so the end-of-pass escalation below can
                # name the real cause instead of listing three guesses.
                # The dominant cause is a conditioned generator reached
                # through the unconditional fallback — see the
                # persistent-miss error message.
                _visual_capture_state(strategy)["last_error"] = (
                    f"{type(_vis_exc).__name__}: {_vis_exc}"
                )
                preds = None

            if preds is not None:
                # Recursively unpack if preds is a tuple or dict
                if isinstance(preds, (tuple, list)):
                    preds = preds[0]

                # If it's still a dict, extract reconstruction/output
                if isinstance(preds, dict):
                    preds = preds.get(
                        "reconstruction",
                        preds.get("output", next(iter(preds.values()), None)),
                    )

                # Safe device extraction for target_batch
                _target_ref = _get_tensor_ref(target_batch)
                _target_device = _target_ref.device if _target_ref is not None else pipeline.device

                if (
                    preds is not None
                    and hasattr(preds, "device")
                    and preds.device != _target_device
                ):
                    preds = preds.to(_target_device)

            if was_training:
                generator.train()

        if preds is not None:
            visual_samples = (preds, target_batch, input_batch)

        # [OVERRIDE] If the strategy cached a synthesized visual prediction
        # from its validation_step (e.g. tissue_params model applies Bloch
        # synthesis and stores the result in _last_visual_pred), use it instead
        # of whatever the raw generator forward pass returned.  For tissue_params
        # models the generator returns a tissue-parameter dict whose first value
        # (rho, Sigmoid → [0,1]) would otherwise produce near-black images.
        _strat_pred = getattr(strategy, "_last_visual_pred", None)
        _strat_tgt = getattr(strategy, "_last_visual_target", None)
        if _strat_pred is not None and _strat_tgt is not None:
            visual_samples = (_strat_pred, _strat_tgt, input_batch)
    return visual_samples
