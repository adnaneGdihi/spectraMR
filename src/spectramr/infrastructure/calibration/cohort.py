"""Calibration-cohort helpers shared by the certificates: batch slicing, subject split, scored pairs.

Host-side, once per run, over the materialised calibration batches; the per-batch work is the
model forward and one tensor op.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.core.seeding import seeded_randperm
from spectramr.data.batch_types import TrainingBatch, batch_as_mapping
from spectramr.models.blocks.kspace_geometry_encoding import support_forward_kwargs


def _fields(batch: Any) -> dict[str, Any] | None:
    """A dict or ``TrainingBatch`` as one key -> value mapping; ``None`` for anything else."""
    if isinstance(batch, dict | TrainingBatch):
        return batch_as_mapping(batch, with_core=True, copy_dict=False)
    return None


def calibration_input_target(batch: Any) -> tuple[Any, Any]:
    """Unpack a calibration batch to ``(model_input, target)``; the runner runs the model itself.

    Handles dict and ``TrainingBatch`` batches (``input`` / ``target``) and 2-tuples. Distinct
    from ``unpack_calibration_pair``, which returns a prediction for the dice/CHD paths.
    """
    fields = _fields(batch)
    if fields is not None:
        return fields.get("input"), fields.get("target")
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]
    raise ValueError(
        "conformal calibration batch must be a dict with input/target or a "
        f"(input, target) tuple; got {type(batch).__name__}"
    )


def batch_size(batch: Any) -> int:
    """Number of images a calibration batch carries (batch axis of its input)."""
    x, _ = calibration_input_target(batch)
    return len(x)


def select_images(batch: Any, keep: list[int]) -> Any:
    """Keep the images at batch-axis positions ``keep`` from a dict or tuple batch.

    Tensors and per-image lists whose length is the batch size are indexed; any other
    field (scalars, shared metadata) is carried through unchanged.
    """
    n = batch_size(batch)
    index = torch.as_tensor(keep, dtype=torch.long)

    def pick(value: Any) -> Any:
        if isinstance(value, torch.Tensor) and value.dim() >= 1 and value.shape[0] == n:
            return value[index]
        if isinstance(value, (list, tuple)) and len(value) == n:
            return type(value)(value[i] for i in keep)
        return value

    fields = _fields(batch)
    if fields is not None:
        return {k: pick(v) for k, v in fields.items()}
    return type(batch)(pick(v) for v in batch)


def count_images(batches: list[Any]) -> int:
    return sum(batch_size(b) for b in batches)


def cap_images(batches: list[Any], n_requested: int) -> tuple[list[Any], int]:
    """Keep exactly ``n_requested`` images from ``batches``; raise when there are fewer."""
    available = count_images(batches)
    if available < n_requested:
        raise ValueError(
            f"n_calibration={n_requested} but the calibration half holds {available} "
            "images; lower n_calibration or enlarge the calibration cohort."
        )
    kept: list[Any] = []
    left = n_requested
    for batch in batches:
        if left == 0:
            break
        size = batch_size(batch)
        if size <= left:
            kept.append(batch)
            left -= size
        else:
            kept.append(select_images(batch, list(range(left))))
            left = 0
    return kept, n_requested


def batch_to_device(batch: Any, device: torch.device | str) -> Any:
    """Move the tensor fields of a dict, ``TrainingBatch`` or tuple batch to ``device``."""
    fields = _fields(batch)
    if fields is not None:
        return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in fields.items()}
    return type(batch)(v.to(device) if isinstance(v, torch.Tensor) else v for v in batch)


def subject_ids(batch: Any, count: int) -> list[str]:
    """One subject id per scored image, from ``batch['subject_id']`` (raises when absent).

    The independence unit of the certificate is the subject; a batch that carries no id
    cannot be grouped, and counting its images as draws is the inflation #1707 describes.
    """
    from spectramr.data.batch_types import read_batch_field

    ids = read_batch_field(batch, "subject_id")
    if ids is None:
        raise ValueError(
            "certification.<dice_risk|pac_bayes>.independence_unit='subject' needs batch['subject_id'] "
            "(the mrixfields and nifti_paired datasets emit it). Declare independence_unit: "
            "'sample' only for a cohort whose scored images are independent draws."
        )
    if isinstance(ids, str):
        ids = [ids]
    ids = [str(i) for i in (ids.tolist() if hasattr(ids, "tolist") else list(ids))]
    if len(ids) != count:
        raise ValueError(f"batch['subject_id'] has {len(ids)} entries for {count} scored images.")
    return ids


def subject_split(batches: list[Any], seed: int) -> tuple[list[Any], list[Any], dict]:
    """Split the cohort into disjoint calibration and test halves by subject.

    Subjects are shuffled with ``seed`` and the first half calibrates. Every image of a
    subject lands on one side, so the test half is exchangeable with, but never the same
    subject as, the calibration half.
    """
    from spectramr.data.batch_types import read_batch_field

    if any(read_batch_field(b, "subject_id") is None for b in batches):
        raise ValueError(
            "conformal/CHD calibration splits by subject and needs batch['subject_id'] on "
            "the calibration (validation) loader; the M4Raw k-space val loader must emit it."
        )
    per_batch = [subject_ids(b, batch_size(b)) for b in batches]
    subjects = sorted({sid for ids in per_batch for sid in ids})
    if len(subjects) < 2:
        raise ValueError(
            "conformal calibration splits by subject and needs at least 2 subjects; "
            f"the cohort has {len(subjects)}."
        )
    order = seeded_randperm(len(subjects), seed)
    n_cal = len(subjects) // 2
    cal_subjects = {subjects[i] for i in order[:n_cal].tolist()}
    calib: list[Any] = []
    test: list[Any] = []
    for batch, ids in zip(batches, per_batch, strict=True):
        cal_idx = [i for i, sid in enumerate(ids) if sid in cal_subjects]
        test_idx = [i for i, sid in enumerate(ids) if sid not in cal_subjects]
        if cal_idx:
            calib.append(select_images(batch, cal_idx))
        if test_idx:
            test.append(select_images(batch, test_idx))
    info = {
        "split_unit": "subject",
        "split_seed": seed,
        "subjects_calibration_pool": n_cal,
        "subjects_test": len(subjects) - n_cal,
    }
    return calib, test, info


def unpack_calibration_pair(batch: Any, model: Any) -> tuple[Any, Any]:
    """Return ``(prediction, target)`` from a calibration batch (dict or ``(input, target)`` tuple).

    Runs ``model(input)`` and unwraps tuple/dict outputs. A batch with no input/target pair
    raises: a skipped batch would be a certificate fitted on less.
    """
    fields = _fields(batch)
    if fields is not None:
        x = fields.get("input")
        target = fields.get("target")
    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
        x, target = batch[0], batch[1]
    else:
        raise ValueError(
            f"calibration batch of type {type(batch).__name__} carries no input/target pair."
        )
    if x is None or target is None:
        raise ValueError("calibration batch carries no input/target pair.")
    # Field-conditioned generators REQUIRE their field kwargs; detect them by signature
    # (no except-TypeError retry, which would mask a real error). A two-field forward
    # (AnatomyFieldRenderer) gets source and target under their own names and the
    # contrast it trained with, so the certificate is measured in distribution (#197).
    fwd = getattr(unwrap_model(model), "forward", model)
    fwd_kwargs: dict[str, Any] = {}
    try:
        params = inspect.signature(fwd).parameters
    except (TypeError, ValueError):
        params = {}
    get = fields.get if fields is not None else (lambda _k, _d=None: _d)
    if "field_strength_target" in params:
        for key in ("field_strength", "field_strength_target"):
            if get(key) is not None:
                fwd_kwargs[key] = get(key)
    elif "field_strength" in params:
        fs = get("field_strength_target", get("field_strength"))
        if fs is not None:
            fwd_kwargs["field_strength"] = fs
    if "contrast_id" in params and get("contrast_id") is not None:
        fwd_kwargs["contrast_id"] = get("contrast_id")
    # A geometry-plane generator raises without ``mask=``; the batch holds only the
    # zero-filled measurement, whose non-zero support is the observation mask.
    if isinstance(x, torch.Tensor):
        fwd_kwargs.update(support_forward_kwargs(unwrap_model(model), x))
    pred = model(x, **fwd_kwargs)
    if isinstance(pred, tuple):
        pred = pred[0]
    if isinstance(pred, dict):
        pred = pred.get("reconstruction", next(iter(pred.values())))
    return pred, target


def foreground_scores(
    batches: list[Any], model: Any, threshold: float | None, device: torch.device | str
) -> Any:
    """Absolute-residual scores of the foreground pixels over ``batches``."""
    from spectramr.infrastructure.calibration.conformal import foreground_mask

    if hasattr(model, "eval"):
        model.eval()
    parts: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in batches:
            pred, target = unpack_calibration_pair(batch_to_device(batch, device), model)
            residual = (pred - target).abs()
            mask = foreground_mask(target, threshold)
            parts.append(residual[mask] if mask is not None else residual.flatten())
    return torch.cat(parts)
