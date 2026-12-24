"""The queue's digest cases beyond the bench chain: shuffles off, a subject sampler, per-subject
sample counts, a deferred start, a remainder carried across passes, direct pops, the weighted and
label samplers, and the two refusals (a visit larger than the queue, a patch larger than the
image). Each runs with 0 and 2 subject-loader threads."""

from __future__ import annotations

from torch.utils.data import SequentialSampler

import spectramr.data.plane as T


def _subjects(n: int, counts=None):
    from tests.unit.data.plane._digest import loader_subject

    out = []
    for i in range(n):
        s = loader_subject(i)
        if counts is not None:
            s["num_samples"] = counts[i]
        out.append(s)
    return out


def _flip():
    return T.Compose([T.RandomFlip(axes=(0, 1, 2)), T.RandomNoise(std=0.1)])


def _dataset(n=5, counts=None, transform=_flip):
    return T.SubjectsDataset(_subjects(n, counts), transform=transform())


CASES = {
    "no_shuffles": lambda: {"shuffle_subjects": False, "shuffle_patches": False},
    "subject_sampler": lambda: {"shuffle_subjects": False, "subject_sampler": SequentialSampler},
    "num_samples": lambda: {"ds": _dataset(counts=[1, 3, 2, 5, 4])},
    "deferred": lambda: {"start_background": False},
    "carry": lambda: {"max_length": 6},
    "weighted": lambda: {"sampler": T.WeightedSampler((8, 8, 6), "seg")},
    "label": lambda: {"sampler": T.LabelSampler((8, 8, 6), "seg", {0: 1, 1: 3})},
    "too_many": lambda: {"samples_per_volume": 12},
    "too_big": lambda: {"sampler": T.UniformSampler((30, 10, 8))},
}


def _queue(case: str, workers: int):
    kw = {"max_length": 10, "samples_per_volume": 4, "num_workers": workers}
    kw.update(CASES[case]())
    ds = kw.pop("ds", None) or _dataset()
    if kw.get("subject_sampler") is SequentialSampler:
        kw["subject_sampler"] = SequentialSampler(ds)
    kw.setdefault("sampler", T.UniformSampler((12, 10, 8)))
    return T.Queue(ds, **kw)


def queue_more() -> dict[str, str]:
    from tests.unit.data.plane._digest import digest

    out = {}
    for case in CASES:
        for workers in (0, 2):
            with T.draw_scope("qm", seed=9):
                try:
                    q = _queue(case, workers)
                    loader = T.SubjectsLoader(q, batch_size=3, num_workers=0)
                    result = [list(loader), list(loader), list(loader)]
                    q.close()
                except Exception as e:  # the error is part of the contract
                    result = f"{type(e).__name__}: {e}"
            out[f"queue+ {case} w={workers}"] = digest(result)
    with T.draw_scope("qm", seed=9):
        q = _queue("carry", 2)
        pops = [q[i] for i in range(2 * len(q) + 3)]
        q.close()
    out["queue+ pops"] = digest([pops, [q.fill_index, q.pass_index]])
    return out
