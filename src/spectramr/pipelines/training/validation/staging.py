"""Staging a validation batch: 4-D/5-D flattening, side fields, square padding and the forward-field selection."""

import dataclasses
import inspect
from typing import Any

import torch

from spectramr.data.batch_types import BatchAdapter, TrainingBatch, reject_targetless_samples
from spectramr.data.collation.device_lift import lift_on_device
from spectramr.data.index.quantitative_records import INPUT_MAP_KEYS
from spectramr.data.layout import ROUTE_LAYOUTS
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

#: Per-sample fields the Pattern-A validation seam may forward to a strategy's
#: ``validation_step``. Single source of truth for the seam AND its unit test.
_VALIDATION_FORWARD_FIELDS: tuple[str, ...] = (
    "b0_map",
    "b1_map",
    "trajectory_measured",
    "trajectory_nominal",
    "field_strength",
    "field_strength_target",
    "field_strength_t",
    "field_strength_source_t",
    "contrast_id",
    # B-1.1 multi-source consensus: the travelling-volunteer tuple and each source's field,
    # so validation can render the variance-reduced consensus mean over all source fields.
    "sources",
    "source_field_strengths",
)


def validation_step_takes_batch_data(strategy_cls: type) -> bool:
    """Whether a ``batch_data`` keyword reaches a ``validation_step`` that names it.

    An override that hides the batch behind ``**kwargs`` still hands it to the base it
    extends; walk the overrides until one names ``batch_data`` or stops taking ``**kwargs``.
    """
    for klass in strategy_cls.__mro__:
        step = klass.__dict__.get("validation_step")
        if step is None:
            continue
        params = inspect.signature(step).parameters
        if "batch_data" in params:
            return True
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return False
    return False


def select_validation_extra_fields(val_batch: Any, vs_params: Any) -> dict[str, Any]:
    """Return the per-sample fields to forward to a Pattern-A ``validation_step``.

    A field is forwarded ONLY when (a) the strategy's ``validation_step`` declares
    it (``key in vs_params``) AND (b) the batch carries it (``key in val_batch``).
    That double gate is load-bearing: it keeps train/val conditioning aligned
    (forwarding ``field_strength``/``field_strength_target``/``contrast_id`` so the
    metric grades the actually-conditioned forward, pitfall #18) and prevents a
    strategy that does not declare a field from receiving an unexpected kwarg.
    ``val_batch`` is a ``TrainingBatch`` whose ``in``/``.get`` fall back to its
    metadata, so the same extraction works for dict- or TrainingBatch-yielding
    loaders.

    ``batch_data`` is forwarded on the same declaration gate but is deliberately
    NOT one of the per-sample fields: those are tensors lifted *out* of the batch,
    whereas this is the batch itself. It is gated only on the declaration (not on
    batch shape) because a strategy that asks for the batch should receive
    whatever the loader produced, and every reader goes through
    ``read_batch_field``, which is shape-agnostic.

    Until this existed, no Pattern-A strategy could see its batch at all: the
    dispatch below passes two tensors, and ``DiffusionTrainingStrategy`` tried to
    recover the batch from ``batch = (input_batch, target_batch)`` -- a tuple, so
    its ``isinstance(batch, dict)`` / ``hasattr(batch, "metadata")`` shim could
    never fire. ``batch_data`` was therefore ``None`` for the whole validation
    path, which sent the k-space compensator into its recompute-and-divide branch
    on batches the loader had already normalized.
    """
    out: dict[str, Any] = {}
    if "batch_data" in vs_params:
        out["batch_data"] = val_batch
    if not hasattr(val_batch, "get"):
        return out
    for _fk in _VALIDATION_FORWARD_FIELDS:
        if _fk in vs_params and _fk in val_batch:
            out[_fk] = val_batch.get(_fk)
    return out


def _depth_into_batch(t: torch.Tensor, spatial_dims: int) -> torch.Tensor:
    """(B, C, H, W, D) -> (B*D, C, H, W) for 2-D networks; volumetric tensors pass through."""
    if t.ndim == 5 and spatial_dims != 3:
        B, C, H, W, D = t.shape
        t = t.permute(0, 4, 1, 2, 3).reshape(B * D, C, H, W)
    return t


def _validation_spatial_dims(config: Any) -> int:
    """The network's native spatial rank: the one owner the validation flatten reads.

    Delegates to :func:`resolve_model_spatial_dims`, so the registry's declaration
    wins over the YAML default and an explicit conflict raises.
    """
    return resolve_model_spatial_dims(config.model)


def _align_side_field(value: Any, raw_input: Any, config: Any) -> Any:
    """A volume side field, flattened and padded exactly as the input is; others pass through.

    Only a 5-D field whose spatial shape and depth match the input is flattened; any other
    tensor is left as it is, so nothing is reshaped on a guess about its layout.
    """
    if not (
        isinstance(value, torch.Tensor)
        and isinstance(raw_input, torch.Tensor)
        and value.ndim == 5
        and raw_input.ndim == 5
        and tuple(value.shape[2:4]) == tuple(raw_input.shape[2:4])
        and value.shape[-1] == raw_input.shape[-1]
    ):
        return value
    flat = _depth_into_batch(value, _validation_spatial_dims(config))
    return _square_pad(flat, config)


def _contrast_per_slice(fields: dict[str, Any], raw_input: Any, flat_input: Any) -> dict[str, Any]:
    """``fields``' contrast ids, repeated for each slice when the flatten moved depth into the batch.

    Done here because only this step still knows the depth; a reader sees 36 rows and 2 ids.
    """
    if not (isinstance(raw_input, torch.Tensor) and raw_input.ndim == 5 and flat_input.ndim == 4):
        return {}
    volumes, depth = raw_input.shape[0], raw_input.shape[-1]
    return {
        key: value.repeat_interleave(depth, dim=0)
        for key in ("contrast_id", "contrast_idx")
        if isinstance(value := fields.get(key), torch.Tensor)
        and value.ndim >= 1
        and value.shape[0] == volumes
    }


def keeps_validation_depth(strategy: Any) -> bool:
    """Whether the strategy declares ``validation_keeps_depth``: it scores whole volumes."""
    return getattr(type(strategy), "validation_keeps_depth", False)


def _input_maps_per_slice(fields: dict[str, Any], config: Any) -> dict[str, Any]:
    """The maps a fit reads per voxel, in the layout of the flattened, padded input."""
    present = [k for k in INPUT_MAP_KEYS.values() if isinstance(fields.get(k), torch.Tensor)]
    if not present:
        return {}
    dims = _validation_spatial_dims(config)
    return {key: _square_pad(_depth_into_batch(fields[key], dims), config) for key in present}


def _flatten_validation_fields(val_batch: Any, config: Any, strategy: Any) -> None:
    """Apply the validation preprocessing to ``val_batch`` in place.

    ``input`` and ``target`` get ``_preprocess_validation_tensor`` (ComplexGuard,
    5D->4D, square pad). Each volume side field matching the input's spatial shape
    (mask, coil maps, marker, ...) gets the same depth flatten and square pad, so it
    stays aligned with the input, and each volume's contrast id is repeated per slice. A fit's
    input maps are aligned too when the batch carries them in ``metadata``. An item of a
    route whose layout ``names_its_axes`` is left as loaded. A strategy that keeps depth gets
    no depth flatten, and its side fields stay as loaded.
    """
    data = getattr(config, "data", None)
    layout = ROUTE_LAYOUTS.get(getattr(data, "dataset_type", None))
    if layout is not None and layout.names_its_axes:
        return
    keep_depth = keeps_validation_depth(strategy)
    if isinstance(val_batch, TrainingBatch):
        raw_input = val_batch.input
        val_batch.input = _preprocess_validation_tensor(raw_input, config, keep_depth)
        val_batch.target = _preprocess_validation_tensor(val_batch.target, config, keep_depth)
        if keep_depth:
            return
        val_batch.mask = _align_side_field(val_batch.mask, raw_input, config)
        val_batch.coil_maps = _align_side_field(val_batch.coil_maps, raw_input, config)
        val_batch.metadata = {
            **val_batch.metadata,
            **_contrast_per_slice(val_batch.metadata, raw_input, val_batch.input),
            **_input_maps_per_slice(val_batch.metadata, config),
        }
    elif isinstance(val_batch, dict):
        raw_input = val_batch.get("input")
        for key, value in list(val_batch.items()):
            if key in ("input", "target"):
                val_batch[key] = _preprocess_validation_tensor(value, config, keep_depth)
            elif not keep_depth:
                val_batch[key] = _align_side_field(value, raw_input, config)
        val_batch.update(_contrast_per_slice(val_batch, raw_input, val_batch.get("input")))
        if not keep_depth:
            val_batch.update(_input_maps_per_slice(val_batch, config))


def _preprocess_validation_tensor(t: Any, config: Any, keep_depth: bool = False) -> Any:
    """Validation tensor prep: ComplexGuard → 5D→4D (2D nets only) → square-pad.

    The 5D→4D depth-into-batch flatten targets 2D networks. Volumetric models
    (``model.spatial_dims == 3`` — e.g. the SLAT slab→volume VAE) natively
    consume 5D ``[B,C,H,W,D]`` slabs and RE-INFLATE depth in their decoder, so
    flattening their input desyncs the 5D pred from the flattened 4D target and
    trips the VAE shape-mismatch raise (2026-07 ldm slab arms, vae.py:340).
    The rank comes from :func:`resolve_model_spatial_dims`, so the registry's
    declaration wins over the YAML default. An unannotated model keeps the
    historical ``spatial_dims`` default of 2.
    """
    if not isinstance(t, torch.Tensor):
        return t
    # 1. ComplexGuard — interleave real/imag into the channel dim.
    if torch.is_complex(t):
        if t.ndim == 4:
            B, C, H, W = t.shape
            t = torch.stack([t.real, t.imag], dim=2).view(B, C * 2, H, W)
        elif t.ndim == 5:
            B, C, H, W, D = t.shape
            t = torch.stack([t.real, t.imag], dim=2).view(B, C * 2, H, W, D)
    # 2. 5D→4D for 2D networks only (volumetric spatial_dims==3 keeps depth).
    if not keep_depth:
        t = _depth_into_batch(t, _validation_spatial_dims(config))
    # 3. Square dimension padding (for Hilbert) — use data/patch dims.
    return _square_pad(t, config, volumes=keep_depth)


def _square_pad(t: torch.Tensor, config: Any, *, volumes: bool = False) -> torch.Tensor:
    """Pad H and W, centred, up to the training crop ``patch_size[:2]``.

    A 5-D ``[B, C, H, W, D]`` tensor is padded only when ``volumes``: a 3-D network takes its own grid.
    """
    data_cfg = getattr(config, "data", None)
    if t.ndim != (5 if volumes else 4) or data_cfg is None:
        return t
    H, W = t.shape[2:4]
    target_size = None
    if (
        data_cfg.sampling.patch_size
        and isinstance(data_cfg.sampling.patch_size, (list, tuple))
        and len(data_cfg.sampling.patch_size) >= 2
    ):
        target_size = data_cfg.sampling.patch_size[:2]

    if target_size is not None and (target_size[0] != H or target_size[1] != W):
        pad_h = max(0, target_size[0] - H)
        pad_w = max(0, target_size[1] - W)
        if pad_h > 0 or pad_w > 0:
            pad = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
            if volumes:  # depth, the last axis, stays
                pad = (0, 0, *pad)
            t = torch.nn.functional.pad(t, pad)
    return t


def _stage_validation_batch(val_batch: Any, strategy: Any, batch_axes: Any) -> Any:
    """A fed batch (already on the device) adapted and lifted, before the validation preprocessing."""
    if not isinstance(val_batch, TrainingBatch) and isinstance(val_batch, dict):
        val_batch = BatchAdapter.from_dict(val_batch, axes=batch_axes)
    reject_targetless_samples(val_batch, strategy=type(strategy).__name__)
    return lift_on_device(val_batch) if isinstance(val_batch, TrainingBatch) else val_batch


def _unpack_validation_pair(strategy: Any, val_batch: Any) -> tuple[Any, Any]:
    """``(input, target)`` for the signature dispatch: the strategy's unpacking, else the batch's."""
    _val_input, _val_target = None, None
    if hasattr(strategy, "_unpack_batch"):
        try:
            _unpacked = strategy._unpack_batch(val_batch)
            if isinstance(_unpacked, (tuple, list)) and len(_unpacked) >= 2:
                _val_input, _val_target = _unpacked[0], _unpacked[1]
        except Exception:
            pass
    if _val_input is None or _val_target is None:
        if isinstance(val_batch, TrainingBatch):
            _val_input = val_batch.input
            _val_target = val_batch.target
        elif isinstance(val_batch, dict):
            _val_input = val_batch.get("input")
            _val_target = val_batch.get("target")
    return _val_input, _val_target


def _batch_field(val_batch: Any, name: str) -> Any:
    return getattr(val_batch, name) if isinstance(val_batch, TrainingBatch) else val_batch.get(name)


def _with_input(val_batch: Any, new_input: Any) -> Any:
    """A shallow copy of ``val_batch`` carrying ``new_input``; ``val_batch`` is not touched."""
    if isinstance(val_batch, TrainingBatch):
        return dataclasses.replace(val_batch, input=new_input)
    return {**val_batch, "input": new_input}
