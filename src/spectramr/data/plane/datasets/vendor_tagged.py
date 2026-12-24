"""``VendorTaggedDataset`` on the plane: the plane M4Raw
dataset re-indexed with the option ``vendor_ids`` and a ``vendor_id`` stamp per entry, so Rust
serves the int64 0-d tensor last, as the owner appends it. The owner looks the id up by the
item's ``source_path``; here an entry's stamp is looked up by its own path, so a drawn
repetition carries its group's vendor. An entry the map lacks raises the owner's ``KeyError`` text
when the index is built, not at the item.
"""

from __future__ import annotations

from collections.abc import Mapping

from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.datasets.m4raw import SOURCE, M4RawRepetitionDataset


class VendorTaggedDataset(M4RawRepetitionDataset):
    """``dataset`` with each item's ``vendor_id`` from ``vendor_by_path`` (entry path to id)."""

    _plane_transform_last = True

    def __init__(self, dataset: M4RawRepetitionDataset, vendor_by_path: Mapping[str, int]) -> None:
        vars(self).update(vars(dataset))
        self._entries = [_stamped(e, vendor_by_path) for e in self._entries]
        options = self._options_for(vendor_map=vendor_by_path)
        self._core = dataset_index(SOURCE, self._entries, options)


def _stamped(entry: tuple, vendors: Mapping[str, int]) -> tuple:
    """``entry`` with its ``vendor_id`` as the last stamp; unchanged when the map lacks its path."""
    vendor = vendors.get(entry[0])
    if vendor is None:
        return entry
    return (*entry[:4], [*entry[4], ("vendor_id", int(vendor))], *entry[5:])
