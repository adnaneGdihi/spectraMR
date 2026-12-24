"""The nodes of the HDF5 fixture (tests/utils/h5_fixture.py): attributes, datasets and groups."""

from __future__ import annotations

from collections.abc import MutableMapping

import numpy as np
import pytest

spectramr_io = pytest.importorskip("spectramr_io", reason="install the spectramr-io wheel")

_ORACLE = "needs the h5py oracle (tests/utils/h5py_oracle.py)"


def unsupported(what: str) -> TypeError:
    return TypeError(f"{what}: {_ORACLE}")


def key_of(name: str) -> str:
    return str(name).strip("/")


class _Attrs(MutableMapping):
    """The attributes of one object, over the dict that holds them; a write to an existing object raises."""

    def __init__(self, backing: dict, *, writable: bool = True) -> None:
        self._d, self._writable = backing, writable

    def __getitem__(self, key):
        return self._d[key]

    def __setitem__(self, key, value) -> None:
        if not self._writable:
            raise unsupported("attribute write on an existing object")
        self._d[key] = value

    def __delitem__(self, key) -> None:
        raise unsupported("attribute delete")

    def __iter__(self):
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)


class Dataset:
    """A dataset read from disk, or buffered for the write at close."""

    def __init__(self, file, name: str, array: np.ndarray | None = None) -> None:
        self._file, self.name = file, name
        self._array = array

    def _read(self) -> np.ndarray:
        if self._array is None:
            try:
                self._array, _ = spectramr_io.read_hdf5(str(self._file._path), self.name)
            except NotImplementedError:
                self._array = np.asarray(spectramr_io.hdf5_string(str(self._file._path), self.name))
        return self._array

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._read().shape)

    @property
    def dtype(self) -> np.dtype:
        return self._read().dtype

    @property
    def ndim(self) -> int:
        return self._read().ndim

    @property
    def size(self) -> int:
        return int(self._read().size)

    @property
    def attrs(self) -> _Attrs:
        if self._array is not None and self._file._buffered(self.name):
            return _Attrs(self._file._dattrs.setdefault(self.name, {}))
        return _Attrs(spectramr_io.hdf5_attrs(str(self._file._path), self.name), writable=False)

    def __len__(self) -> int:
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._read(), dtype=dtype)

    def __getitem__(self, index):
        array = self._read()
        return array[()] if index == () else array[index]

    def __setitem__(self, index, value) -> None:
        self._file._assign(self.name, self._read(), index, value)
        self._array = None


class Group:
    """A group read from disk or created for writing; ``prefix`` is its path from the root."""

    def __init__(self, file, prefix: str) -> None:
        self._file, self._prefix = file, prefix

    @property
    def name(self) -> str:
        return "/" + self._prefix

    def _full(self, name: str) -> str:
        return "/".join(p for p in (self._prefix, key_of(name)) if p)

    @property
    def attrs(self) -> _Attrs:
        return self._file._group_attrs(self._prefix)

    def create_dataset(self, name, *args, **kwargs) -> Dataset:
        return self._file.create_dataset(self._full(name), *args, **kwargs)

    def create_group(self, name) -> Group:
        return self._file.create_group(self._full(name))

    require_group = create_group

    def __setitem__(self, name, value) -> None:
        self.create_dataset(name, data=value)

    def __getitem__(self, name):
        return self._file._get(self._full(name))

    def _children(self) -> list[str]:
        return self._file._members(self._prefix)

    def keys(self) -> list[str]:
        return self._children()

    def __iter__(self):
        return iter(self._children())

    def __len__(self) -> int:
        return len(self._children())

    def __contains__(self, name) -> bool:
        try:
            self._file._get(self._full(name))
        except KeyError:
            return False
        return True

    def items(self):
        return [(k, self[k]) for k in self._children()]

    def values(self):
        return [self[k] for k in self._children()]
