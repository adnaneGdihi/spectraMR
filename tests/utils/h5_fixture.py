"""HDF5 fixtures and read-backs for the tests, through spectramr_io (no h5py).

The names follow the h5py calls the fixtures used to make, so a test reads ``with h5fx.File(p, "w") as f:``.
What spectramr_io cannot write raises ``TypeError`` naming the oracle (tests/utils/h5py_oracle.py).
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np

from tests.utils.h5_nodes import Dataset, Group, _Attrs, spectramr_io
from tests.utils.h5_nodes import key_of as _key
from tests.utils.h5_nodes import unsupported as _unsupported


class File(Group):
    """``h5py.File`` for the fixtures: ``"r"`` reads, ``"w"`` and ``"a"``/``"r+"`` write at close."""

    def __init__(self, path, mode: str = "r", **options) -> None:
        if options:
            raise _unsupported(f"File options {sorted(options)}")
        if mode not in ("r", "w", "a", "r+", "w-", "x"):
            raise ValueError(f"unknown mode {mode!r}")
        self._path, self._mode = Path(path), mode
        self._arrays: dict[str, np.ndarray] = {}
        self._strings: dict[str, str] = {}
        self._dattrs: dict[str, dict] = {}
        self._root_attrs: dict = {}
        self._groups: dict[str, dict] = {}
        self._replace: dict[str, np.ndarray] = {}
        self._dropped: list[str] = []
        self._opts: dict[str, dict] = {}
        self._closed = False
        if mode == "r" and not self._path.exists():
            raise FileNotFoundError(f"Unable to open file: {self._path}")
        if mode in ("w-", "x") and self._path.exists():
            raise FileExistsError(f"Unable to create file: {self._path}")
        super().__init__(self, "")

    @property
    def _writing(self) -> bool:
        return self._mode != "r"

    @property
    def _on_disk(self) -> bool:
        return self._mode in ("r", "a", "r+") and self._path.exists()

    def _buffered(self, name: str) -> bool:
        return name in self._arrays or name in self._strings

    @property
    def attrs(self) -> _Attrs:
        return self._group_attrs("")

    def _group_attrs(self, prefix: str) -> _Attrs:
        if prefix == "":
            if self._writing:
                return _Attrs(self._root_attrs)
            return _Attrs(spectramr_io.hdf5_attrs(str(self._path), "/"), writable=False)
        if prefix in self._groups:
            return _Attrs(self._groups[prefix])
        if self._on_disk and not self._buffered_below(prefix):
            return _Attrs(spectramr_io.hdf5_attrs(str(self._path), prefix), writable=False)
        raise _unsupported("attributes of a group read from disk")

    def _buffered_below(self, prefix: str) -> bool:
        return any(k.startswith(prefix + "/") for k in (*self._arrays, *self._strings))

    def create_group(self, name) -> Group:
        if not self._writing:
            raise _unsupported("create_group on a file opened for reading")
        key = _key(name)
        self._groups.setdefault(key, {})
        return Group(self, key)

    require_group = create_group

    def create_dataset(self, name, shape=None, dtype=None, data=None, **options) -> Dataset:
        if not self._writing:
            raise _unsupported("create_dataset on a file opened for reading")
        key = _key(name)
        if key in self._arrays or key in self._strings:
            raise ValueError(f"Unable to create dataset (name already exists): {key}")
        known = {"compression", "compression_opts", "shuffle", "chunks"}
        if set(options) - known:
            raise _unsupported(f"create_dataset options {sorted(set(options) - known)}")
        if data is None:
            data = np.zeros(shape, dtype=dtype or np.float32)
        elif isinstance(data, (str, bytes)) or (
            isinstance(data, np.ndarray) and data.ndim == 0 and data.dtype.kind in "SU"
        ):
            text = data.item() if isinstance(data, np.ndarray) else data
            self._strings[key] = text
            return Dataset(self, key, np.asarray(text))
        array = np.array(data, dtype=dtype)
        if array.dtype.kind in "OUSV":
            raise _unsupported(f"dataset {key} of dtype {array.dtype}")
        self._arrays[key] = array
        self._opts[key] = {k: v for k, v in options.items() if v not in (None, False)}
        return Dataset(self, key, array)

    def __setitem__(self, name, value) -> None:
        self.create_dataset(name, data=value)

    def __delitem__(self, name) -> None:
        key = _key(name)
        if key in self._arrays or key in self._strings:
            self._arrays.pop(key, None)
            self._strings.pop(key, None)
            return
        if not self._writing or "/" in key or not self._on_disk:
            raise _unsupported(f"delete of {key!r}")
        if sum(m.startswith(key) for m in self._members("")) != 1:
            raise _unsupported(f"delete of {key!r}, whose name prefixes a sibling")
        self._dropped.append(key)

    def _assign(self, key: str, current: np.ndarray, index, value) -> None:
        """``ds[index] = value``: in the buffer, or as a replaced dataset of an existing file."""
        if not self._writing:
            raise _unsupported("dataset write on a file opened for reading")
        if key in self._arrays:
            self._arrays[key][index] = value
            return
        updated = np.array(self._replace.get(key, current), copy=True)
        updated[index] = value
        self._replace[key] = updated

    def _members(self, prefix: str) -> list[str]:
        names = {
            k[len(prefix) :].lstrip("/").split("/")[0]
            for k in (*self._arrays, *self._strings, *self._groups)
            if k.startswith(prefix) and k != prefix
        }
        if self._on_disk:
            with contextlib.suppress(KeyError):
                names |= {m[0] for m in spectramr_io.hdf5_members(str(self._path), prefix or "/")}
        return sorted(names)

    def _get(self, key: str):
        if key in self._arrays:
            return Dataset(self, key, self._arrays[key])
        if key in self._strings:
            return Dataset(self, key, np.asarray(self._strings[key]))
        if key in self._groups or any(
            k.startswith(key + "/") for k in (*self._arrays, *self._strings)
        ):
            return Group(self, key)
        if self._on_disk:
            parent, _, leaf = key.rpartition("/")
            try:
                for name, kind, _s, _d in spectramr_io.hdf5_members(str(self._path), parent or "/"):
                    if name == leaf:
                        return Dataset(self, key) if kind == "dataset" else Group(self, key)
            except KeyError:
                pass
        raise KeyError(f"Unable to open object (object {key!r} doesn't exist)")

    def __getitem__(self, name):
        return self._get(_key(name))

    def _plan(self) -> tuple[dict, dict]:
        """The ``write_h5`` options of the buffered datasets; refuses what it cannot keep."""
        filtered = {k: o for k, o in self._opts.items() if "compression" in o or o.get("shuffle")}
        kinds = {
            (o.get("compression"), o.get("compression_opts"), o.get("shuffle", False))
            for o in filtered.values()
        }
        if len(kinds) > 1:
            raise _unsupported("datasets with different compression settings")
        options: dict = {}
        if kinds:
            compression, opts, shuffle = kinds.pop()
            options = {
                "compression": compression,
                "compression_opts": opts,
                "shuffle": shuffle,
                "filtered": list(filtered),
            }
        chunks = {
            k: o["chunks"] for k, o in self._opts.items() if o.get("chunks") not in (None, True)
        }
        if chunks:
            options["chunks"] = chunks
        for key in self._groups:
            if not any(k.startswith(key + "/") for k in (*self._arrays, *self._strings)):
                raise _unsupported(f"empty group {key!r}")
            if self._groups[key]:
                raise _unsupported(f"attributes of group {key!r}")
        return options, {k: v for k, v in self._dattrs.items() if v}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._writing:
            return
        options, dattrs = self._plan()
        arrays, attrs = dict(self._arrays), dict(self._root_attrs)
        extras = {"strings": self._strings} if self._strings else {}
        if dattrs:
            extras["dataset_attrs"] = dattrs
        if self._dropped:
            spectramr_io.rewrite_h5(str(self._path), str(self._path), drop_prefix=self._dropped)
        if self._replace:
            if self._mode == "w" or not self._path.exists():
                raise _unsupported("a replaced dataset of a new file")
            spectramr_io.rewrite_h5(str(self._path), str(self._path), replace=self._replace)
        if self._mode == "w" or not self._path.exists():
            spectramr_io.write_h5(str(self._path), arrays, attrs=attrs or None, **options, **extras)
        elif extras or dattrs:
            raise _unsupported("strings or dataset attributes added to an existing file")
        elif arrays or attrs:
            spectramr_io.append_h5(str(self._path), arrays, attrs or None, **options)

    def __enter__(self) -> File:
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        if exc_type is None:
            self.close()
        else:
            self._closed = True


def write(path, arrays: dict, attrs: dict | None = None, **options) -> None:
    """Write ``arrays`` (``{name: array}``) and root ``attrs`` to ``path``."""
    spectramr_io.write_h5(str(path), arrays, attrs=attrs, **options)


def read(path, name: str | None = None) -> np.ndarray:
    """The dataset ``name`` (the file's only one when ``None``)."""
    return spectramr_io.read_hdf5(str(path), name)[0]
