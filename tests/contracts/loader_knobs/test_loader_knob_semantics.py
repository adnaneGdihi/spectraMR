"""Behaviour around the knob table: precedence, defaults, auto patch, the known-list hygiene."""

from __future__ import annotations

import dataclasses
import json

import pytest

from spectramr.config.schemas.data.loader import DataLoaderConfigSchema
from spectramr.config.schemas.data.modes import ModeSamplerSchema
from spectramr.config.schemas.data.sampling import DataSamplingConfigSchema
from spectramr.data.builders.queue_config import TorchIOQueueConfig
from tests.contracts.loader_knobs.checks import HERE, known_unread
from tests.contracts.loader_knobs.knob_specs import KNOBS

_M = "data.modes.train.sampler."
_S = "data.sampling."


def test_modes_train_block_wins_over_sampling_entirely(build):
    # Documented block-level precedence (data_rules.derived_modes): a declared train block
    # replaces data.sampling.samples_per_volume/queue_length, even the ones it leaves unset.
    only_type = {_M + "type": "uniform", _S + "samples_per_volume": 3, _S + "queue_length": 7}
    seen = build(only_type, route="queue").observed
    assert (seen["samples_per_volume"], seen["queue_length"]) == (4, 100)
    both = {_M + "samples_per_volume": 5, _M + "queue_length": 9, _S + "samples_per_volume": 3}
    seen = build(both, route="queue").observed
    assert (seen["samples_per_volume"], seen["queue_length"]) == (5, 9)


def test_patch_size_auto_builds_with_a_resolver(build):
    seen = build(
        {_S + "patch_size": "auto", _S + "slice_size": [16, 16]},
        route="dataloader",
        resolver=lambda slice_hw: ((8, 8), {}),
    )
    assert seen.provenance["patch_plan"]["loader_patch"] == [8, 8, 1]


def test_train_sampler_shuffle_reaches_the_plain_dataloader_route(build):
    # config/schemas/data/modes.py:48 declares shuffle as "shuffle subjects in the queue".
    for declared in (True, False):
        seen = build({_M + "shuffle": declared}, route="dataloader").observed
        assert seen["shuffle_subjects"] is declared


def test_a_train_block_that_replaces_explicit_sampling_values_is_stamped_and_warned(build, caplog):
    only_type = {_M + "type": "uniform", _S + "samples_per_volume": 3, _S + "queue_length": 7}
    with caplog.at_level("WARNING"):
        built = build(only_type, route="queue")
    assert built.provenance["train_sampler_overrides"] == {
        "samples_per_volume": {"sampling": 3, "applied": 4},
        "queue_length": {"sampling": 7, "applied": 100},
    }
    assert "replaces explicit data.sampling values" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING"):
        quiet = build({_S + "samples_per_volume": 3}, route="queue")  # no block: nothing replaced
    assert quiet.provenance["train_sampler_overrides"] == {}
    assert "replaces explicit" not in caplog.text


def test_patch_size_auto_without_a_resolver_raises(build):
    with pytest.raises(ValueError, match="resolver"):
        build({_S + "patch_size": "auto", _S + "slice_size": [16, 16]}, route="dataloader")


def test_a_serial_loader_leaves_the_worker_only_knobs_unread(build):
    seen = build({"data.loader.multiprocessing_context": "spawn"}, route="dataloader").observed
    assert seen["num_workers"] == 0 and seen["multiprocessing_context"] is None
    assert seen["timeout"] == 0 and seen["prefetch_factor"] is None


def test_the_schema_owns_the_defaults_the_queue_config_does_not_repeat():
    loader, sampling = DataLoaderConfigSchema.model_fields, DataSamplingConfigSchema.model_fields
    queue = {f.name: f.default for f in dataclasses.fields(TorchIOQueueConfig)}
    owned = {
        "batch_size",
        "num_workers",
        "persistent_workers",
        "pin_memory",
        "patch_size",
        "queue_length",
        "samples_per_volume",
    }
    assert {n for n in owned if queue[n] is not dataclasses.MISSING} == set()
    pairs = {
        name: (loader[name].default, queue[name])
        for name in ("prefetch_factor", "multiprocessing_context", "worker_timeout_s")
    }
    mode = ModeSamplerSchema.model_fields
    pairs |= {
        f"modes.{n}": (sampling[n].default, mode[n].default)
        for n in ("queue_length", "samples_per_volume")
    }
    differ = sorted(n for n, (a, b) in pairs.items() if _as_tuple(a) != _as_tuple(b))
    assert differ == sorted(
        json.loads((HERE / "_known_unread.json").read_text())["default_disagreements"]
    )


def _as_tuple(value):
    return tuple(value) if isinstance(value, (list, tuple)) else value


def test_known_entries_name_a_real_knob_and_carry_evidence():
    ids = {(k.name, k.route) for k in KNOBS}
    for (name, route, kind), entry in known_unread().items():
        assert (name, route) in ids and kind in {"applied", "validated", "stamped"}
        assert entry["reason"].strip()
        path, line = entry["evidence"].rsplit(":", 1)
        source = (HERE.parents[2] / path).read_text().splitlines()
        assert 1 <= int(line) <= len(source), entry["evidence"]


def test_inventory_covers_every_knob_and_every_reader_line_still_says_so():
    inventory = json.loads((HERE / "knob_inventory.json").read_text())["knobs"]
    assert {k.yaml_path for k in KNOBS} <= {k["name"] for k in inventory}
    root = HERE.parents[2]
    for knob in inventory:
        for site in [knob["schema"], *knob["readers"]]:
            path, line = site["where"].rsplit(":", 1)
            text = (root / path).read_text().splitlines()[int(line) - 1]
            assert site["token"] in text, (
                f"{knob['name']}: {site['where']} no longer holds {site['token']!r}"
            )
