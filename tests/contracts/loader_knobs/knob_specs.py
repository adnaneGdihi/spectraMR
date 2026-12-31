"""One row per (loader or queue knob, route): the sentinel, what must be observed, what must raise."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spectramr.data.plane.loader_kwargs import NOT_APPLICABLE

DL, Q = "dataloader", "queue"
_SAME = object()


@dataclass(frozen=True)
class Knob:
    name: str  # YAML path under data. / validation.; "[val]" marks the validation loader
    route: str
    sentinel: Any
    observe: str  # key of Built.observed that must carry the sentinel
    expect: Any = _SAME  # observed value the sentinel must produce (default: the sentinel)
    extra: dict = field(default_factory=dict)  # companion overrides the sentinel needs to bite
    invalid: tuple = ()
    stamp: Any = None  # path into Built.provenance, a callable on it, or None (no record)
    stamped: Any = _SAME  # value the record must hold (default: expect)
    build_kw: dict = field(default_factory=dict)
    path: str = ""  # real YAML path when ``name`` carries a role tag

    @property
    def id(self) -> str:
        return f"{self.name}@{self.route}"

    @property
    def yaml_path(self) -> str:
        return self.path or self.name

    @property
    def expected(self) -> Any:
        return self.sentinel if self.expect is _SAME else self.expect

    @property
    def stamped_value(self) -> Any:
        return self.expected if self.stamped is _SAME else self.stamped


def _w(role: str, key: str) -> tuple[str, str, str]:
    return ("workers", role, key)


def _t(*keys: str) -> tuple[str, ...]:
    return ("data", "train", *keys)


_L, _S, _M = "data.loader.", "data.sampling.", "data.modes.train.sampler."
_ONE = {_L + "num_workers": 1}
_VAL1 = {"validation.loader.num_workers": 1}
_CUDA = {"cuda": True}
_CLAMP = {"topology": (4, 16.0)}


def _val(key: str, observe: str, sentinel: Any, **kw: Any) -> Knob:
    return Knob(f"{_L}{key}[val]", DL, sentinel, observe, extra=_VAL1, path=_L + key, **kw)


KNOBS: tuple[Knob, ...] = (
    # --- plain DataLoader route (modes.train.sampler.type: full) ---
    Knob(_L + "batch_size", DL, 4, "batch_size", invalid=(0, -1), stamp=_t("batch_size")),
    Knob(_L + "num_workers", DL, 1, "num_workers", invalid=(-1,), stamp=_w("train", "workers")),
    Knob(
        _L + "reserved_cores",
        DL,
        3,
        "num_workers",
        expect=1,
        extra={_L + "num_workers": 4},
        invalid=(-1,),
        stamp=_w("train", "reserved_cores"),
        stamped=3,
        build_kw=_CLAMP,
    ),
    Knob(
        _L + "prefetch_factor",
        DL,
        5,
        "prefetch_factor",
        extra=_ONE,
        invalid=(0, "fast", True),
        stamp=_t("prefetch_factor"),
    ),
    Knob(
        _L + "persistent_workers",
        DL,
        False,
        "persistent_workers",
        expect=NOT_APPLICABLE,
        stamped=False,
        extra=_ONE,
        invalid=("maybe",),
        stamp=_w("train", "persistent"),
    ),
    Knob(
        _L + "pin_memory",
        DL,
        False,
        "pin_memory",
        invalid=("maybe",),
        build_kw=_CUDA,
        stamp=_t("pin_memory"),
    ),
    Knob(
        _L + "multiprocessing_context",
        DL,
        "spawn",
        "multiprocessing_context",
        expect=NOT_APPLICABLE,
        stamped="spawn",
        extra=_ONE,
        invalid=("bogus", ""),
        stamp=_w("train", "multiprocessing_context"),
    ),
    Knob(
        _L + "worker_timeout_s",
        DL,
        77.0,
        "timeout",
        expect=NOT_APPLICABLE,
        stamped=77.0,
        extra=_ONE,
        invalid=(-1.0,),
        stamp=_w("train", "worker_timeout_s"),
    ),
    # --- the validation loader the same build returns ---
    Knob(
        "validation.loader.num_workers[val]",
        DL,
        1,
        "val_num_workers",
        path="validation.loader.num_workers",
        invalid=(-1,),
        stamp=_w("val", "workers"),
    ),
    Knob(
        "validation.loader.batch_size[val]",
        DL,
        3,
        "val_batch_size",
        path="validation.loader.batch_size",
        invalid=(0,),
        stamp=("data", "val", "batch_size"),
    ),
    _val("prefetch_factor", "val_prefetch_factor", 5, stamp=("data", "val", "prefetch_factor")),
    _val(
        "persistent_workers",
        "persistent_workers",
        False,
        expect=NOT_APPLICABLE,
        stamp=_w("val", "persistent"),
        stamped=False,
    ),
    _val(
        "pin_memory", "val_pin_memory", False, build_kw=_CUDA, stamp=("data", "val", "pin_memory")
    ),
    _val(
        "multiprocessing_context",
        "multiprocessing_context",
        "spawn",
        expect=NOT_APPLICABLE,
        stamped="spawn",
        stamp=_w("val", "multiprocessing_context"),
    ),
    _val(
        "worker_timeout_s",
        "timeout",
        77.0,
        expect=NOT_APPLICABLE,
        stamp=_w("val", "worker_timeout_s"),
        stamped=77.0,
    ),
    # --- patch queue route (the default) ---
    Knob(_L + "batch_size", Q, 3, "batch_size", invalid=(0,), stamp=_t("batch_size")),
    Knob(_L + "num_workers", Q, 1, "num_workers", invalid=(-1,), stamp=_w("train", "workers")),
    Knob(
        _L + "reserved_cores",
        Q,
        3,
        "num_workers",
        expect=1,
        extra={_L + "num_workers": 4},
        invalid=(-1,),
        stamp=_w("train", "reserved_cores"),
        stamped=3,
        build_kw=_CLAMP,
    ),
    Knob(
        _L + "prefetch_factor",
        Q,
        7,
        "prefetch_factor",
        extra=_ONE,
        invalid=(0, "fast", True),
        stamp=_t("subject_prefetch"),  # the queue stamps the resolved subject-loader depth
    ),
    Knob(
        _L + "persistent_workers",
        Q,
        True,
        "persistent_workers",
        expect=NOT_APPLICABLE,
        stamped=True,
        extra=_ONE,
        invalid=("maybe",),
        stamp=_w("train", "persistent"),
    ),
    Knob(
        _L + "pin_memory",
        Q,
        False,
        "pin_memory",
        invalid=("maybe",),
        build_kw=_CUDA,
        stamp=_t("pin_memory"),
    ),
    Knob(
        _L + "multiprocessing_context",
        Q,
        "spawn",
        "multiprocessing_context",
        expect=NOT_APPLICABLE,
        stamped="spawn",
        invalid=("bogus", ""),
        stamp=_w("train", "multiprocessing_context"),
    ),
    Knob(
        _L + "worker_timeout_s",
        Q,
        77.0,
        "timeout",
        expect=NOT_APPLICABLE,
        stamped=77.0,
        invalid=(-1.0,),
        stamp=_w("train", "worker_timeout_s"),
    ),
    Knob(_S + "queue_length", Q, 6, "queue_length", invalid=(0,), stamp=_t("queue_length")),
    Knob(_M + "queue_length", Q, 9, "queue_length", invalid=(0,), stamp=_t("queue_length")),
    Knob(
        _S + "samples_per_volume",
        Q,
        3,
        "samples_per_volume",
        invalid=(0, -2),
        stamp=_t("samples_per_volume"),
    ),
    Knob(
        _M + "samples_per_volume",
        Q,
        5,
        "samples_per_volume",
        invalid=(0,),
        stamp=_t("samples_per_volume"),
    ),
    Knob(
        _S + "patch_size",
        Q,
        [8, 8, 1],
        "patch_size",
        expect=(8, 8, 1),
        invalid=("banana", [0, 16, 1]),
        stamp=("patch_plan", "loader_patch"),
    ),
    Knob(
        _M + "type[label]",
        Q,
        "label",
        "sampler",
        expect="LabelSampler",
        path=_M + "type",
        extra={_M + "label_name": "seg"},
        invalid=("bogus", "grid", "temporal_uniform"),
        stamp=_t("sampler"),
    ),
    Knob(
        _M + "type[weighted]",
        Q,
        "weighted",
        "sampler",
        expect="WeightedSampler",
        path=_M + "type",
        extra={_M + "probability_map": "pm"},
        stamp=_t("sampler"),
    ),
    Knob(
        _M + "label_name",
        Q,
        "seg",
        "probability_map",
        extra={_M + "type": "label"},
        stamp=_t("sampler_args", "label_name"),
    ),
    Knob(
        _M + "label_probabilities",
        Q,
        {0: 1.0, 1: 3.0},
        "label_probabilities",
        extra={_M + "type": "label", _M + "label_name": "seg"},
        stamp=_t("sampler_args", "label_probabilities"),
    ),
    Knob(
        _M + "probability_map",
        Q,
        "pm",
        "probability_map",
        extra={_M + "type": "weighted"},
        stamp=_t("sampler_args", "probability_map"),
    ),
    Knob(
        _M + "shuffle",
        Q,
        False,
        "shuffle_subjects",
        invalid=("maybe",),
        stamp=_t("shuffle_subjects"),
    ),
    Knob(
        _M + "shuffle",
        DL,
        False,
        "shuffle_subjects",
        invalid=("maybe",),
        stamp=_t("epoch_sampler"),
        stamped="ResumableSequentialSampler",
    ),
)
