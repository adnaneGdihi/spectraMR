"""``ImageCollateStrategy`` and ``SlabCollateStrategy`` on ``native.collate_image``.

Bitwise the owner's tensors; the differences (refusals) are in spectramr_io's README.
Equivalence: bitwise with the owners. Peak memory: the batch.
"""

from __future__ import annotations

from typing import Any, ClassVar

from spectramr.data.plane._native import native


def as_dicts(batch: list[Any]) -> list[Any]:
    """``TrainingBatch`` items as the image owner unpacks them (metadata merged at top level)."""
    from spectramr.data.batch_types import TrainingBatch

    if not batch or not isinstance(batch[0], TrainingBatch):
        return batch
    out = []
    for item in batch:
        d = {"input": item.input, "target": item.target}
        if item.mask is not None:
            d["mask"] = item.mask
        if item.metadata:
            d.update(item.metadata)
        out.append(d)
    return out


def _reads(item: Any, key: str) -> tuple:
    t = item[key]
    t = t.data if hasattr(t, "affine") else t
    return t.data_ptr(), t.shape, t.dtype


class _Native:
    _strategy = ""
    #: The options that decide the depth axis, by their ``layout_check.CollationPlan`` field.
    _depth_options: ClassVar[dict[str, str]] = {}

    def __init__(self, options: dict[str, Any], threads: int | None) -> None:
        self.options = options
        self.threads = threads
        native.collate_check_options(self._strategy, options)

    def depth_handling(self) -> dict[str, bool]:
        """What this collate does to the depth axis, as ``CollationPlan`` fields."""
        return {field: bool(self.options[name]) for field, name in self._depth_options.items()}

    def collate(self, batch: list[Any], out: dict[str, Any] | None = None) -> dict[str, Any]:
        return native.collate_image(
            self._strategy, as_dicts(batch), self.options, out, self.threads
        )

    def layout(self, batch: list[Any]) -> dict[str, Any]:
        """``{key: (shape, dtype)}`` of every tensor ``collate`` writes. A key whose items are an
        earlier key's tensors, written to the same shape and dtype, is left out: given a buffer of
        its own it would stop being that key's alias, and the bytes would be held and sent twice."""
        items = as_dicts(batch)
        seen: set[tuple] = set()
        layout = {}
        for key, spec in native.collate_layout(self._strategy, items, self.options).items():
            reads = (spec, *(_reads(item, key) for item in items))
            if reads not in seen:
                layout[key] = spec
            seen.add(reads)
        return layout


class ImageCollateStrategy(_Native):
    """``data/collation/strategies.py::ImageCollateStrategy``."""

    _strategy = "image"
    _depth_options: ClassVar[dict[str, str]] = {
        "squeeze_depth": "squeeze_depth_dim",
        "flatten_3d_to_2d": "flatten_3d_to_2d",
    }

    def __init__(
        self,
        padding_mode: str = "zeros",
        padding_value: float = 0.0,
        allow_variable_shapes: bool = False,
        squeeze_depth_dim: bool = False,
        flatten_3d_to_2d: bool = False,
        validate_nans: bool = True,
        on_unequal_extent: str = "pad",
        threads: int | None = None,
    ) -> None:
        super().__init__(
            {
                "padding_mode": padding_mode,
                "padding_value": float(padding_value),
                "allow_variable_shapes": allow_variable_shapes,
                "squeeze_depth_dim": squeeze_depth_dim,
                "flatten_3d_to_2d": flatten_3d_to_2d,
                "validate_nans": validate_nans,
                "on_unequal_extent": on_unequal_extent,
            },
            threads,
        )


class SlabCollateStrategy(_Native):
    """``data/collation/strategies.py::SlabCollateStrategy``."""

    _strategy = "slab"
    _depth_options: ClassVar[dict[str, str]] = {"slab": "flat_input"}

    def __init__(
        self,
        padding_mode: str = "zeros",
        padding_value: float = 0.0,
        flat_input: bool = True,
        target_mode: str = "middle",
        validate_nans: bool = True,
        on_unequal_extent: str = "pad",
        threads: int | None = None,
    ) -> None:
        super().__init__(
            {
                "padding_mode": padding_mode,
                "padding_value": float(padding_value),
                "flat_input": flat_input,
                "target_mode": target_mode,
                "validate_nans": validate_nans,
                "on_unequal_extent": on_unequal_extent,
            },
            threads,
        )


__all__ = ["ImageCollateStrategy", "SlabCollateStrategy", "as_dicts"]
