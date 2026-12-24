"""The outcomes of the Python twins as static goldens, replayed without importing them.

``owner = twin(__name__, "spectramr.data.transforms.coil_subset")`` returns a proxy. Each
attribute read, call, item read, ``len`` and iteration pops the next outcome of the running test's
tape and checks it names the same operation: a frozen value (``_twin_codec``), a further proxy, or
the raised exception, with the warnings and global RNG states the twin left. Arguments are not
compared; the plane side of each test is computed afresh against the frozen outcome.

The tapes were recorded from the twins and cannot be re-recorded. A mismatch is a finding: replace
the test with a plane golden rather than editing the tape.
"""

from __future__ import annotations

import builtins
import importlib
import inspect
import os
import random
import re
import warnings
from typing import Any

import numpy as np
import torch

from tests.unit.data.plane._twin_codec import _in, doomed, thaw
from tests.unit.data.plane._twin_store import _Store, _Tape, store_for

__all__ = ["signature_params", "twin", "twin_input", "twin_run"]

_ACTIVE: list[tuple[_Store, _Tape]] = []


def test_key(nodeid: str) -> str:
    """The node's name with object addresses dropped, so a re-collection finds it."""
    return re.sub(r"0x[0-9a-fA-F]+", "0x", nodeid.split("::", 1)[1])


def begin(module_file: str, nodeid: str) -> None:
    store = store_for(module_file)
    key = test_key(nodeid)
    store.seen[key] = n = store.seen.get(key, 0) + 1
    # Only tapes with events were written: a missing one is a test that never used the twin.
    tape = store.tapes.get(f"{key}#{n}", _Tape([]))
    _ACTIVE.append((store, tape))


def abandon() -> None:
    """The running test failed: its tape stops where the test stopped, so the restoring writes of
    its teardown (``monkeypatch`` undo) are not checked against it."""
    if _ACTIVE:
        _ACTIVE[-1][1].abandoned = True


def end() -> None:
    _, tape = _ACTIVE.pop()
    if not tape.abandoned and tape.pos != len(tape.events):
        raise AssertionError(f"twin tape not exhausted ({tape.pos}/{len(tape.events)})")


def _set_rng(state: dict) -> None:
    setters = {
        "torch": torch.set_rng_state,
        "numpy": np.random.set_state,
        "python": random.setstate,
    }
    for name, value in state.items():
        setters[name](value)


def _exc_class(qualname: str, bases: list[str], msg: str) -> type:
    """A class named as the recorded one, under the real class when it outlives the twins."""
    module, _, name = qualname.partition(":")
    base: Any = None
    if not doomed(module):
        try:
            base = importlib.import_module(module)
            for part in name.split("."):
                base = getattr(base, part)
        except (ImportError, AttributeError):
            base = None
    if not isinstance(base, type):
        base = next(
            (getattr(builtins, b) for b in bases if isinstance(getattr(builtins, b, None), type)),
            Exception,
        )
    init = lambda self, *a: BaseException.__init__(self, msg)  # noqa: E731
    return type(name.rsplit(".", 1)[-1], (base,), {"__init__": init, "__str__": lambda self: msg})


def _make_exc(event: dict, store: _Store) -> BaseException:
    """The recorded exception: the real class with its arguments when that class outlives the
    twins (builtins included), else a stand-in of the same name and message."""
    module, _, name = event["raise"].partition(":")
    if not doomed(module) and "args" in event:
        try:
            cls: Any = importlib.import_module(module)
            for part in name.split("."):
                cls = getattr(cls, part)
            exc = cls(*thaw(event["args"], store.blobs))
            if str(exc) == event["msg"]:
                return exc
        except Exception:  # fall through to the stand-in
            pass
    return _exc_class(event["raise"], event["bases"], event["msg"])()


def _tape(home: _Store) -> tuple[_Store, _Tape]:
    return _ACTIVE[-1] if _ACTIVE else (home, home.tape("<module>"))


def _op(proxy: TwinProxy, op: str) -> Any:
    home, label = object.__getattribute__(proxy, "_home"), object.__getattribute__(proxy, "_label")
    what = f"{label}{op}"
    if not _ACTIVE and what.endswith("="):
        # a monkeypatch undo after the tape closed; on the shared module tape it couples tests
        return None
    if not _ACTIVE and os.environ.get("PYTEST_CURRENT_TEST", "").endswith("(call)"):
        # pytest builds a second package node when a file of another directory is collected
        # between two plane files, and the second node does not get the autouse fixture.
        raise RuntimeError(
            f"the _twin_tape fixture did not run, so {what} has no tape: pass the test files "
            "in directory order."
        )
    store, tape = _tape(home)
    if tape.abandoned and what.endswith("="):
        return None
    if tape.pos >= len(tape.events):
        raise AssertionError(f"twin tape exhausted at {what}")
    event = tape.events[tape.pos]
    tape.pos += 1
    if event["op"] != what:
        raise AssertionError(f"twin tape expected {event['op']!r}, test did {what!r}")
    for module, name, bases, msg in event.get("warn", []):
        # The builtin class itself, so xdist can resolve the category by name.
        cls = (
            getattr(builtins, name)
            if module == "builtins"
            else _exc_class(f"{module}:{name}", bases, _in(msg))
        )
        warnings.warn(_in(msg), cls, stacklevel=3)
    if "rng" in event:
        _set_rng(thaw(event["rng"], store.blobs))
    if "raise" in event:
        raise _make_exc(dict(event, msg=_in(event["msg"])), store)
    if "proxy" in event:
        return TwinProxy(home, what)
    return thaw(event["value"], store.blobs)


class TwinProxy:
    """One twin object: a module, class, instance or function, read from the tape."""

    def __init__(self, home: _Store, label: str) -> None:
        object.__setattr__(self, "_home", home)
        object.__setattr__(self, "_label", label)

    def __getattr__(self, name: str) -> Any:
        return _op(self, f".{name}")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _op(self, "()")

    def __getitem__(self, key: Any) -> Any:
        return _op(self, "[]")

    def __setattr__(self, name: str, value: Any) -> None:
        _op(self, f".{name}=")

    def __bool__(self) -> bool:
        return _op(self, ".__bool__")

    def __len__(self) -> int:
        return _op(self, ".__len__")

    def __iter__(self) -> Any:
        return iter(_op(self, ".__iter__"))


def twin(caller: str, module: str) -> TwinProxy:
    """The twin ``module`` for the test module named ``caller`` (its ``__name__``)."""
    file = importlib.import_module(caller).__file__ if caller != "__main__" else None
    return TwinProxy(store_for(str(file)), module.rsplit(".", 1)[-1])


def is_twin(v: Any) -> bool:
    return isinstance(v, TwinProxy)


#: What stands for a twin input: never read, since the twin's outcomes are on the tape.
REPLAY_INPUT = object()


def twin_input(stand_in: Any = None) -> Any:
    """The input handed to a twin, which reads none: ``stand_in()`` (the same entries built on the
    plane, for test code that reads the input back) or :data:`REPLAY_INPUT`."""
    return stand_in() if stand_in is not None else REPLAY_INPUT


def twin_run(fn: Any, *args: Any) -> Any:
    """The recorded outcome of ``fn(*args)``, which reached inside the twins; ``fn`` is not run
    and only its qualified name is matched against the tape."""
    if not _ACTIVE:
        raise RuntimeError("twin_run outside a test")
    store, _ = _ACTIVE[-1]
    return _op(TwinProxy(store, "run"), f":{fn.__qualname__}")


def signature_params(obj: Any, attr: str | None = None) -> list[str]:
    """The parameters of ``obj`` (or of its ``attr``, e.g. ``"__init__"``) as text; for a proxy, read
    from the tape. A dunder is named by ``attr`` because the proxy answers its own dunders."""

    def params(o: Any) -> list[str]:
        return [
            str(p) for p in inspect.signature(getattr(o, attr) if attr else o).parameters.values()
        ]

    return twin_run(params, obj) if isinstance(obj, TwinProxy) else params(obj)
