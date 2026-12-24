"""Bitwise digests of the plane's outputs: every tensor's bytes, dtype and shape, the history
(value types included), the draw counters, the input after the call and the error text.

``python -m tests.unit.data.plane._digest`` prints the current digests as the JSON
``bitwise_digests.json`` holds; regenerate it only for a change meant to alter outputs.
"""

from __future__ import annotations

import hashlib
import json
import warnings

import numpy as np
import torch

import spectramr.data.plane as T
from tests.unit.data.plane._digest_cases import chain, families, op_cases


def _enc(h, v) -> None:
    if isinstance(v, torch.Tensor):
        t = v.contiguous()
        h.update(f"T{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    elif isinstance(v, np.ndarray):
        h.update(f"A{v.dtype}{v.shape}".encode())
        h.update(np.ascontiguousarray(v).tobytes())
    elif isinstance(v, T.Subject):
        h.update(b"S")
        for k, x in v.items():
            h.update(repr(k).encode())
            _enc(h, x)
        _enc(h, v.applied_transforms)
        h.update(f"draws{v._plane_draws}".encode())
    elif isinstance(v, dict):
        h.update(f"D{type(v).__name__}".encode())
        for k, x in v.items():
            h.update(repr(k).encode())
            _enc(h, x)
    elif isinstance(v, list | tuple):
        h.update(f"L{type(v).__name__}{len(v)}".encode())
        for x in v:
            _enc(h, x)
    elif callable(v):
        h.update(f"F{getattr(v, '__qualname__', type(v).__name__)}".encode())
    else:
        h.update(f"{type(v).__name__}:{v!r}".encode())


def digest(v) -> str:
    h = hashlib.sha256()
    _enc(h, v)
    return h.hexdigest()[:16]


def family_subject(i: int, shape=(24, 20, 16)):
    g = torch.Generator().manual_seed(300 + i)
    t1 = torch.rand((2, *shape), generator=g) * 100
    t2 = torch.rand((1, *shape), generator=g).double()
    seg = (torch.rand((1, *shape), generator=g) > 0.7).to(torch.int16)
    seg[:, :4] = 0
    u8 = (torch.rand((1, *shape), generator=g) * 255).to(torch.uint8)
    aff = np.array([[1.0, 0, 0, 3], [0, 1.2, 0, -2], [0, 0, 2.0, 5], [0, 0, 0, 1]])
    return T.Subject(
        t1=T.ScalarImage(tensor=t1, affine=aff),
        t2=T.ScalarImage(tensor=t2, affine=aff),
        u8=T.ScalarImage(tensor=u8, affine=aff),
        seg=T.LabelMap(tensor=seg, affine=aff),
        name=f"s{i}",
    )


def loader_subject(i: int, shape=(1, 24, 20, 16)):
    g = torch.Generator().manual_seed(100 + i)
    img = torch.rand(shape, generator=g) * 100
    lab = (torch.rand(shape, generator=g) > 0.6).to(torch.int16)
    t2 = torch.rand(shape, generator=g).double()
    aff = np.diag([1.0, 1.2, 2.0, 1.0])
    return T.Subject(
        t1=T.ScalarImage(tensor=img, affine=aff),
        t2=T.ScalarImage(tensor=t2, affine=aff),
        seg=T.LabelMap(tensor=lab, affine=aff),
        name=f"s{i}",
        index=i,
    )


def family(name: str) -> dict[str, str]:
    """Per op: six scopes (two pass indices), the input after the call, the history replayed on a
    fresh subject for two of them; the error text when the op raises. Then a chain of them."""
    builds, out = families(T)[name], {}
    for b, build in enumerate(builds):
        outs = []
        for k in range(6):
            s = family_subject(k)
            try:
                with T.draw_scope(f"f{k}", pass_index=k % 2, seed=11):
                    result = build()(s)
                outs += [result, s]
                if k < 2:
                    outs.append(result.get_composed_history()(family_subject(k)))
            except Exception as e:  # the error is part of the contract
                outs.append(f"{type(e).__name__}: {e}")
        out[f"{name}[{b}]"] = digest(outs)
    s = family_subject(9)
    with T.draw_scope("chain", seed=12):
        members = T.Compose([b() for b in builds if "mask" not in repr(b())][:6])
        try:
            outs = [members(s), s]
        except Exception as e:
            outs = [f"{type(e).__name__}: {e}"]
    out[f"{name}[chain]"] = digest(outs)
    return out


def ops() -> dict[str, str]:
    out = {}
    for name, build in op_cases(T).items():
        outs = []
        for k in range(6):
            s = loader_subject(k)
            with T.draw_scope(f"op{k}", pass_index=k % 2, seed=5):
                result = build()(s)
            outs += [result, s]
            if k == 0:
                outs.append(result.get_composed_history()(loader_subject(k)))
        out[name] = digest(outs)
    return out


def loader() -> dict[str, str]:
    out = {}
    for lam in (False, True):
        for shuffle in (False, True):
            for workers in (0, 1, 4):
                ds = T.SubjectsDataset([loader_subject(i) for i in range(8)], chain(T, lam))
                batches = T.SubjectsLoader(ds, batch_size=3, num_workers=workers, shuffle=shuffle)
                with T.draw_scope("x", seed=7):
                    out[f"loader lam={lam} shuffle={shuffle} w={workers}"] = digest(
                        [list(batches), list(batches)]
                    )
    return out


def queue() -> dict[str, str]:
    out = {}
    for lam in (False, True):
        for workers in (0, 1, 4):
            ds = T.SubjectsDataset([loader_subject(i) for i in range(6)], chain(T, lam))
            with T.draw_scope("q", seed=8):
                q = T.Queue(
                    ds, max_length=10, samples_per_volume=4,
                    sampler=T.UniformSampler((12, 10, 8)), num_workers=workers,
                )  # fmt: skip
                batches = T.SubjectsLoader(q, batch_size=4, num_workers=0)
                out[f"queue lam={lam} w={workers}"] = digest([list(batches), list(batches)])
            q.close()
    return out


SECTIONS = {**{f: (lambda f=f: family(f)) for f in families(T)}, "ops": ops}
SECTIONS.update(loader=loader, queue=queue)
SECTIONS["project"] = lambda: __import__(
    "tests.unit.data.plane._digest_project", fromlist=["project"]
).project()
SECTIONS["queue+"] = lambda: __import__(
    "tests.unit.data.plane._digest_queue", fromlist=["queue_more"]
).queue_more()
SECTIONS["project+"] = lambda: __import__(
    "tests.unit.data.plane._digest_project_more", fromlist=["project_more"]
).project_more()
SECTIONS["director"] = lambda: __import__(
    "tests.unit.data.plane._digest_director", fromlist=["director"]
).director()
SECTIONS["datasets"] = lambda: __import__(
    "tests.unit.data.plane._digest_datasets", fromlist=["datasets"]
).datasets()


def compute(section: str) -> dict[str, str]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return SECTIONS[section]()
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    frozen = {"digests": {}}
    for section in SECTIONS:
        frozen["digests"].update(compute(section))
    print(json.dumps(frozen, indent=1))
