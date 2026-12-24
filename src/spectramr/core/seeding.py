"""The one seed handler: derive named stream seeds from a master seed, and seed the libraries.

``derive_seed`` is a pure function of (formula, root seed, stream name, scope); a ``SeedPlan`` fixes
the roots, data rank and user overrides of one run. Host-side, once per run.
"""

from __future__ import annotations

import os
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import torch

from spectramr.core.device_backend import backend_for
from spectramr.core.device_capabilities import probe_device_capabilities
from spectramr.core.env_names import CUBLAS_WORKSPACE_CONFIG
from spectramr.core.native_extension import extension_for
from spectramr.core.parallel_groups import dp_rank
from spectramr.core.seed_hash import SEED_FORMULA, derive_seed, stream_hash, stream_spec
from spectramr.core.seed_streams import (
    STREAM_SPECS,
    UNCONTROLLED,
    UNCONTROLLED_SEED_FIELDS,
    RankClass,
    Root,
    SeedStream,
)

_IO = extension_for("spectramr.core.seeding draws seeded permutations in spectramr_io", ("torch_randperm",))

SEED_RULE_VERSION = "1.b5"  # stamped only: names the handler revision that wrote a record


class Determinism(StrEnum):
    OFF = "off"
    WARN = "warn"
    STRICT = "strict"

    @classmethod
    def coerce(cls, value: Any) -> Determinism:
        """The enum, or its legacy bool spelling (True -> warn, False -> off); else raises."""
        if isinstance(value, bool):
            return cls.WARN if value else cls.OFF
        try:
            return cls(value)
        except ValueError:
            raise ValueError(
                f"determinism {value!r} is not one of {[m.value for m in cls]}"
            ) from None


@dataclass(frozen=True)
class SeedPlan:
    master: int
    split: int = 42
    data_rank: int = 0
    overrides: tuple[tuple[str, int], ...] = ()
    determinism: Determinism = Determinism.WARN
    strict: bool = False

    @classmethod
    def from_settings(cls, settings: Any, data_rank: int = 0) -> SeedPlan:
        seeds = settings.run.seeds
        overrides = tuple(
            (s.value, v)
            for s in SeedStream
            if STREAM_SPECS[s].user_facing
            and (v := getattr(seeds, STREAM_SPECS[s].seeds_key or s.value)) is not None
        )
        training = getattr(settings, "training", None)
        # A settings object without a training block takes the schema's default (off).
        mode = Determinism.OFF if training is None else Determinism.coerce(training.deterministic)
        return cls(settings.run.seed, seeds.split, data_rank, overrides, mode, seeds.strict)

    @classmethod
    def for_data(cls, settings: Any) -> SeedPlan:
        """The plan a data builder draws from: this process's data-parallel rank."""
        return cls.from_settings(settings, dp_rank())

    def _root(self, stream: SeedStream) -> int:
        spec = STREAM_SPECS[stream]
        override = dict(self.overrides).get(stream.value)
        if override is not None:
            return override
        if spec.default is not None:
            return spec.default
        return self.split if spec.root is Root.SPLIT else self.master

    def root_seed(self, name: str) -> int:
        """The root ``stream(name, ...)`` hashes under: the override, the fixed default, the split
        seed or the master, by the stream's spec. A consumer that derives the stream's seeds itself
        (spectramr_io's ``run_seed`` options) takes this root."""
        return self._root(SeedStream(name))

    def global_seed(self) -> int:
        """The seed of the global torch / numpy / random RNGs on this data rank (identity: master + rank)."""
        return self.master + self.data_rank

    def numpy_seed(self) -> int:
        """``global_seed`` for NumPy, which takes at most 32 bits: identity below 2**32, hashed above."""
        seed = self.global_seed()
        return seed if 0 <= seed < 2**32 else stream_hash(seed, "numpy_global", ()) % 2**32

    def stream_bits(self, name: str, *scope: int | str, bits: int = 32) -> int:
        """``stream(name, *scope)`` reduced to ``bits`` bits, for a consumer whose generator takes fewer."""
        return self.stream(name, *scope) % (1 << bits)

    def split_seed(self, *scope: int | str) -> int:
        """The seed a dataset split draws from; the one owner spectramr_io's splits are fed by.

        ``()`` is the split root as is (``run.seeds.split``, or a ``split`` override), so seed 42
        keeps today's npy_slice order. ``(purpose, dataset)`` hashes it through the ``split_draw``
        stream; any other scope length raises.
        """
        root = self._root(SeedStream.SPLIT)
        if not scope:
            return root
        stream_spec(SeedStream.SPLIT_DRAW.value, scope)
        return stream_hash(dict(self.overrides).get(SeedStream.SPLIT_DRAW.value, root), SeedStream.SPLIT_DRAW.value, scope)

    def few_shot_seed(self, dataset_type: str) -> int:
        """The few-shot draw seed of a run that leaves ``few_shot.seed`` unset."""
        return self.split_seed("few_shot", dataset_type)

    def partition_seed(self, dataset_type: str) -> int:
        """The seed every train/val/test partition of ``dataset_type`` draws with."""
        return self.split_seed("partition", dataset_type)

    def stream(self, name: str, *scope: int | str) -> int:
        spec = stream_spec(name, scope)
        if spec.verbatim:  # fixed by design: the constant or its override, as is
            return self._root(SeedStream(name))
        items = (
            (*scope, "data_rank", self.data_rank) if spec.rank is RankClass.PER_DATA_RANK else scope
        )
        return stream_hash(self._root(SeedStream(name)), name, items)

    def generator(
        self, name: str, *scope: int | str, device: str | torch.device = "cpu"
    ) -> torch.Generator:
        return torch.Generator(device=device).manual_seed(self.stream(name, *scope))

    def python_random(self, name: str, *scope: int | str) -> random.Random:
        return random.Random(self.stream(name, *scope))

    def numpy_generator(self, name: str, *scope: int | str) -> np.random.Generator:
        return np.random.default_rng(self.stream(name, *scope))

    def provenance(self) -> dict[str, Any]:
        overrides = dict(self.overrides)
        return {
            "master": self.master,
            "split": self.split,
            "rule_version": SEED_RULE_VERSION,
            "formula": SEED_FORMULA,
            "writer_rank": 0,
            "data_rank": self.data_rank,
            "numpy_seed": self.numpy_seed(),
            "streams": {
                s.value: {
                    "root_seed": self._root(s),
                    "root": STREAM_SPECS[s].root.value,
                    "rank_class": STREAM_SPECS[s].rank.value,
                    "scope_keys": list(STREAM_SPECS[s].scope),
                    "migrated": STREAM_SPECS[s].migrated,
                }
                for s in SeedStream
            },
            "overrides": overrides,
            "strict_admission": self.strict,
            "uncontrolled": [
                {"site": site, "reason": reason}
                for site, reason in {
                    **{k: f.reason for k, f in UNCONTROLLED_SEED_FIELDS.items()},
                    **UNCONTROLLED,
                }.items()
            ],
            "determinism": {
                "mode": self.determinism.value,
                "cublas_workspace_config": os.environ.get(CUBLAS_WORKSPACE_CONFIG),
                "device_family": _device_family(),
            },
        }


def _device_family() -> str:
    capability = probe_device_capabilities().capability
    return "cpu" if capability is None else "sm_{}{}".format(*capability)


def worker_init(plan: SeedPlan, worker_id: int) -> None:
    """Install the plan in this worker and seed its NumPy and ``random``.

    A forkserver or spawn worker does not inherit the parent's installed plan, so every plan reader
    (the twin's call seed, the draw streams) would see none without this. torch's per-epoch
    ``initial_seed`` varies the seed.
    """
    install_plan(plan)
    seed = plan.stream(SeedStream.DATA_WORKER, worker_id, torch.initial_seed())
    np.random.seed(seed % 2**32)
    random.seed(seed)


#: Columns every metrics CSV carries, constant per file; readers must not take them for metrics.
SEED_STAMP_COLUMNS: tuple[str, ...] = ("seed", "split_seed", "seed_rule_version", "determinism")


def seed_stamp() -> dict[str, Any]:
    """The run's seed columns for a CSV row; empty when no plan is installed (a unit-test writer)."""
    if _ACTIVE is None:
        return {}
    return {
        "seed": _ACTIVE.master,
        "split_seed": _ACTIVE.split,
        "seed_rule_version": SEED_RULE_VERSION,
        "determinism": _ACTIVE.determinism.value,
    }


_ACTIVE: SeedPlan | None = None


def install_plan(plan: SeedPlan) -> None:
    """Make ``plan`` the run's record for checkpoint capture; one plan per process."""
    global _ACTIVE
    _ACTIVE = plan


def active_plan() -> SeedPlan | None:
    return _ACTIVE


def require_plan() -> SeedPlan:
    if _ACTIVE is None:
        raise RuntimeError("no SeedPlan is installed (seed_and_check_health installs one per run)")
    return _ACTIVE


def run_seed() -> int:
    """The installed plan's master seed, for a record or a banner; raises without a plan."""
    return int(require_plan().master)


def plan_data_sample_root(plan: SeedPlan) -> int:
    """The root ``data_sample`` hashes under for ``plan``, for a consumer that derives its own draws."""
    return plan.root_seed("data_sample")


def data_sample_root(settings: Any) -> int:
    """:func:`plan_data_sample_root` of the plan a builder derives from ``settings``."""
    return plan_data_sample_root(SeedPlan.for_data(settings))


def generator_from_seed(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    """A generator on ``device`` seeded with ``seed`` (derived from a stream by the caller)."""
    return torch.Generator(device=device).manual_seed(int(seed))


def seeded_randperm(n: int, seed: int) -> torch.Tensor:
    """``torch.randperm(n, generator=Generator().manual_seed(seed))`` drawn in spectramr_io (bitwise)."""
    return torch.from_numpy(_IO.torch_randperm(int(n), int(seed)))


@contextmanager
def rng_scope(device: str | torch.device, seed: int) -> Iterator[None]:
    """Seed the global torch RNG for the block; the caller's state returns after it."""
    backend = backend_for(device)
    kwargs = (
        {"devices": list(range(backend.device_count())), "device_type": backend.device_type}
        if backend.is_accelerator
        else {"devices": []}
    )
    with torch.random.fork_rng(**kwargs):
        torch.default_generator.manual_seed(int(seed))
        if backend.is_accelerator:
            backend.manual_seed_all(int(seed))
        yield


def seed_global(seed: int) -> None:  # the caller's explicit seed, applied to the global RNG
    torch.manual_seed(int(seed))


def active_seeds_record() -> dict[str, Any] | None:
    return None if _ACTIVE is None else _ACTIVE.provenance()


__all__ = [
    "SEED_FORMULA", "SEED_RULE_VERSION", "SEED_STAMP_COLUMNS", "Determinism", "SeedPlan",
    "active_plan", "active_seeds_record", "derive_seed", "generator_from_seed", "install_plan",
    "require_plan", "rng_scope", "seed_global", "seed_stamp", "seeded_randperm", "worker_init",
]  # fmt: skip
