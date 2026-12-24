"""Thaw a twin's recorded outputs from JSON plus raw tensor bytes.

Tensors and arrays keep their exact bytes, dtype and shape. Subjects and images come back as
:class:`FrozenSubject` and :class:`FrozenImage` (class name, data, affine, history); a callable
comes back as a :class:`FrozenCallable` that equals any callable of the same qualified name.
"""

from __future__ import annotations

import importlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

DOOMED = (
    "spectramr.data.transforms",
    "spectramr.data.volumes",
    "spectramr.data.patches",
    "spectramr.data.datasets",
    "spectramr.data.backend",
    "torchio",
)


#: ``[tmp_path, tempfile dir, basetemp]`` of the running test, written as tokens so a tape
#: replays in another session and whatever number pytest gives the test's directory.
BASETEMP: list[str] = []
_TOKENS = ("<tmp_path>", "<tempfile>", "<basetemp>")


def _in(s: str) -> str:
    for path, token in zip(BASETEMP, _TOKENS, strict=False):
        s = s.replace(token, path)
    return s


def doomed(module: str) -> bool:
    return any(module == d or module.startswith(d + ".") for d in DOOMED)


class FrozenImage(dict):
    """An image as the twin returned it: ``data`` (alias ``tensor``), ``affine``, class name, and
    the image's other entries (``complex_layout``, ``path``...) as dict items."""

    def __init__(self, data: torch.Tensor, affine: np.ndarray, extra: dict | None = None) -> None:
        super().__init__(extra or {})
        self.data = data
        self.affine = affine

    @property
    def spatial_shape(self) -> tuple[int, ...]:
        return tuple(self.data.shape[1:])

    @property
    def tensor(self) -> torch.Tensor:
        return self.data

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.data.shape)

    def __eq__(self, other: object) -> bool:
        data = getattr(other, "data", None)
        return (
            isinstance(data, torch.Tensor)
            and type(other).__name__ == type(self).__name__
            and data.dtype == self.data.dtype
            and torch.equal(data, self.data)
            and np.array_equal(np.asarray(getattr(other, "affine", None)), self.affine)
        )

    __hash__ = object.__hash__


class FrozenSubject(dict):
    """A subject: its entries in order and its ``applied_transforms``."""

    def __init__(self, items: dict, history: list) -> None:
        super().__init__(items)
        self.applied_transforms = history

    def get_images_dict(self, intensity_only: bool = True) -> dict:
        return {k: v for k, v in self.items() if isinstance(v, FrozenImage)}

    def get_images(self, intensity_only: bool = True) -> list:
        return list(self.get_images_dict(intensity_only).values())


class FrozenCallable:
    def __init__(self, qualname: str) -> None:
        self.__qualname__ = qualname

    def __eq__(self, other: object) -> bool:
        return getattr(other, "__qualname__", None) == self.__qualname__

    def __hash__(self) -> int:
        return hash(self.__qualname__)

    def __repr__(self) -> str:
        return f"<frozen {self.__qualname__}>"


class FrozenObject:
    """A dataclass or enum member of a doomed module: its type name and fields as attributes."""

    def __init__(self, type_name: str, fields: dict) -> None:
        self.__dict__.update(fields)
        self._frozen_type = type_name

    def __repr__(self) -> str:
        return f"<frozen {self._frozen_type} {self.__dict__}>"


_IMAGE_CLASSES: dict[str, type] = {}


def _image_class(name: str) -> type:
    if name not in _IMAGE_CLASSES:
        _IMAGE_CLASSES[name] = type(name, (FrozenImage,), {})
    return _IMAGE_CLASSES[name]


def _resolve(spec: str) -> Any:
    module, _, qual = spec.partition(":")
    obj: Any = importlib.import_module(module)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


def thaw(v: Any, blobs: Any) -> Any:
    if isinstance(v, str):
        return _in(v)
    if v is None or isinstance(v, bool | int):
        return v
    if isinstance(v, list):
        return [thaw(x, blobs) for x in v]
    (tag, payload), *_ = v.items()
    if tag == "__float__":
        return float(payload)
    if tag == "__complex__":
        return complex(float(payload[0]), float(payload[1]))
    if tag == "__tensor__":
        dtype = getattr(torch, v["dtype"].removeprefix("torch."))
        raw = torch.from_numpy(np.array(blobs[f"b{payload}"], dtype=np.uint8))
        return (
            raw.view(dtype).reshape(v["shape"])
            if raw.numel()
            else torch.empty(v["shape"], dtype=dtype)
        )
    if tag == "__ndarray__":
        return (
            np.frombuffer(blobs[f"b{payload}"].tobytes(), np.dtype(v["dtype"]))
            .reshape(v["shape"])
            .copy()
        )
    if tag == "__objarray__":
        out = np.empty(len(payload), dtype=object)
        out[:] = thaw(payload, blobs)
        return out.reshape(v["shape"])
    if tag == "__npscalar__":
        return thaw(payload, blobs)[0]
    if tag == "__generator__":
        g = torch.Generator(device=v["device"])
        g.set_state(thaw(payload, blobs))
        return g
    if tag == "__dtype__":
        return getattr(torch, payload.removeprefix("torch."))
    if tag == "__device__":
        return torch.device(payload)
    if tag == "__size__":
        return torch.Size(payload)
    if tag == "__path__":
        return Path(_in(payload))
    if tag == "__slice__":
        return slice(*(thaw(x, blobs) for x in payload))
    if tag == "__range__":
        return range(*payload)
    if tag == "__subject__":
        items = {thaw(k, blobs): thaw(x, blobs) for k, x in payload}
        # Images that shared an object or a data tensor when frozen share it again.
        for key, first, same in v.get("shared", ()):
            if same:
                items[key] = items[first]
            else:
                items[key].data = items[first].data
        return FrozenSubject(items, thaw(v["history"], blobs))
    if tag == "__image__":
        extra = {k: thaw(x, blobs) for k, x in v.get("extra", {}).items()}
        return _image_class(payload)(thaw(v["data"], blobs), thaw(v["affine"], blobs), extra)
    if tag == "__tuple__":
        return tuple(thaw(x, blobs) for x in payload)
    if tag == "__set__":
        return (frozenset if v["frozen"] else set)(thaw(x, blobs) for x in payload)
    if tag == "__dict__":
        return (OrderedDict if v["ordered"] else dict)(
            (thaw(k, blobs), thaw(x, blobs)) for k, x in payload
        )
    if tag == "__enum__":
        return _resolve(payload)[v["name"]]
    if tag == "__dataclass__":
        return _resolve(payload)(**{k: thaw(x, blobs) for k, x in v["fields"].items()})
    if tag == "__object__":
        return FrozenObject(payload, thaw(v["fields"], blobs))
    if tag == "__callable__":
        return FrozenCallable(payload)
    raise ValueError(f"unknown frozen tag {tag!r}")
