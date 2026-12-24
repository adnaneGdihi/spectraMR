"""The batch of a chain that runs on the device: collated raw, finished after the chain.

``DeviceCollate`` stacks the items as the dataset gives them, before any transform: images keep
their dict (``data``, ``affine``, ``type``), which the chain reads. Items of unequal extent make
one *part* per run of equal items, since a chain runs on one tensor per image. ``finish`` turns the
parts the chain returned into the batch ``ImageCollateStrategy`` makes of the host chain's items:
image dicts become their tensors, unequal extents are centre-padded with a ``<key>_padding`` record,
a depth of 1 is squeezed. Equivalence: the image collate's layout and values. Peak memory: a second
copy of a padded key while it is written; one part is only relabelled.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.data.batch_types import HOST_KEYS
from spectramr.data.plane._native import native
from spectramr.data.plane.collation.precision_guard import check_batch_precision
from spectramr.data.precision import PrecisionPlan

__all__ = ["PARTS", "WORK", "DeviceCollate", "collate_refusal", "is_image"]

#: The keys of a raw batch: its parts (``DeviceCollate``), and the work that finishes it.
PARTS, WORK = "\0parts", "\0chain"

#: The padding modes that fill with one value; the others copy edge voxels.
_FILLS = ("zeros", "constant")


def is_image(value: Any) -> bool:
    """Whether ``value`` is a collated image dict."""
    return isinstance(value, Mapping) and "data" in value and "affine" in value


def collate_refusal(name: str, options: Mapping[str, Any]) -> str | None:
    """Why the collate ``name`` with ``options`` cannot follow a device chain, or None."""
    if name != "image":
        return f"the {name!r} collate"
    if options["padding_mode"] not in _FILLS:
        return f"data.collation.padding_mode {options['padding_mode']}"
    if options["allow_variable_shapes"]:
        return "data.collation.allow_variable_shapes"
    return None


def _signature(item: Any) -> tuple:
    out = []
    for key, v in item.items():
        t = v.data if hasattr(v, "affine") else v
        if isinstance(t, torch.Tensor):
            out.append((key, tuple(t.shape), t.dtype))
    return tuple(out)


def _buffer(value: Any) -> tuple:
    t = value.data if hasattr(value, "affine") else value
    return t.data_ptr(), t.shape, t.stride(), t.dtype


def _is_flag(value: Any) -> bool:
    """A stage's per-item bool stamp, kept on the host; the image collate gives these as a list."""
    host = isinstance(value, torch.Tensor) and value.device.type == "cpu"
    return host and value.dtype is torch.bool and value.dim() == 1


def _part(items: list[Any], pin: bool) -> dict[str, Any]:
    """The items stacked by key; keys over one buffer in every item share the batch's buffer, so
    it is copied and transformed once."""
    keys = list(items[0])
    if any(set(item) != set(keys) for item in items[1:]):
        odd = sorted(set().union(*items) - set.intersection(*(set(i) for i in items)))
        raise ValueError(f"batch items disagree on keys: {odd} present in only some")
    out: dict[str, Any] = {}
    first: dict[tuple, Any] = {}
    for key in keys:
        column = [item[key] for item in items]
        image = hasattr(column[0], "affine")
        if not image and not torch.is_tensor(column[0]):
            out[key] = column
            continue
        where = (image, *(_buffer(v) for v in column))
        if where not in first:
            [first[where]] = native.plane_collate([{key: v} for v in column], pin).values()
            out[key] = first[where]
        elif image:
            rest = [{f: v[f] for f in v if f != "data"} for v in column]
            [labels] = native.plane_collate([{key: r} for r in rest]).values()
            out[key] = {"data": first[where]["data"], **labels}
        else:
            out[key] = first[where]
    return out


@dataclass(frozen=True)
class DeviceCollate:
    """The two halves of the image collate around a device chain; ``options`` are its options."""

    options: Mapping[str, Any]
    precision: PrecisionPlan
    pin: bool = False

    def __call__(self, items: Sequence[Any]) -> list[dict[str, Any]]:
        """The items as parts, in order; each part's items have equal shapes."""
        native.plane_check_links(list(items))
        runs: list[list[Any]] = []
        last = None
        for item in items:
            now = _signature(item)
            if now != last:
                runs.append([])
            runs[-1].append(item)
            last = now
        return [_part(run, self.pin) for run in runs]

    def finish(self, parts: list[Mapping[str, Any]]) -> dict[str, Any]:
        """The batch of the chain's outputs ``parts``."""
        out: dict[str, Any] = {}
        if any(set(p) != set(parts[0]) for p in parts[1:]):
            raise ValueError("the device chain gave the batch's items different keys")
        done: dict[tuple, tuple[torch.Tensor, Any]] = {}
        for key in parts[0]:
            values = [p[key]["data"] if is_image(p[key]) else p[key] for p in parts]
            if key not in HOST_KEYS and _is_flag(values[0]):
                values = [v.tolist() for v in values]
            if not isinstance(values[0], torch.Tensor):
                out[key] = values[0] if len(values) == 1 else [v for one in values for v in one]
                continue
            buffers = tuple((v.data_ptr(), v.shape, v.stride(), v.dtype) for v in values)
            if buffers not in done:
                done[buffers] = self._joined(key, values)
            tensor, record = done[buffers]
            if record is not None:
                out[f"{key}_padding"] = record
            out[key] = tensor
        check_batch_precision(out, self.precision)
        return out

    def _joined(self, key: str, values: list[torch.Tensor]) -> tuple[torch.Tensor, Any]:
        extents = {tuple(v.shape[1:]) for v in values}
        record = None
        if len(extents) > 1:
            tensor, record = self._padded(key, values, extents)
        else:
            tensor = values[0] if len(values) == 1 else torch.cat(values)
        if self.options["squeeze_depth_dim"] and tensor.dim() == 5 and tensor.shape[-1] == 1:
            tensor = tensor.squeeze(-1)
        return tensor, record

    def _padded(self, key: str, values: list[torch.Tensor], extents: set[tuple]) -> tuple:
        if len({len(e) for e in extents}) > 1 or len({e[0] for e in extents}) > 1:
            raise ValueError(
                f"Batch key {key!r} mixes channel counts or ranks {sorted(extents)}; padding "
                "would align different coils or contrasts."
            )
        if self.options["on_unequal_extent"] == "raise":
            raise ValueError(
                f"Training batch key {key!r} mixes spatial extents {sorted(extents)}. Fix the "
                "extents (data.crop_or_pad, data.resample, batch_size 1) or set "
                "data.collation.train_unequal_extents: pad."
            )
        largest = tuple(max(axis) for axis in zip(*extents, strict=True))
        rows = sum(v.shape[0] for v in values)
        out = values[0].new_full((rows, *largest), self.options["padding_value"])
        record: list[Any] = []
        at = 0
        for v in values:
            low = [(m - n) // 2 for n, m in zip(v.shape[1:], largest, strict=True)]
            widths = [(lo, m - n - lo) for lo, n, m in zip(low, v.shape[1:], largest, strict=True)]
            where = tuple(slice(lo, lo + n) for lo, n in zip(low, v.shape[1:], strict=True))
            out[(slice(at, at + v.shape[0]), *where)] = v
            same = tuple(v.shape[1:]) == largest
            record += [None if same else list(widths) for _ in range(v.shape[0])]
            at += v.shape[0]
        return out, record
