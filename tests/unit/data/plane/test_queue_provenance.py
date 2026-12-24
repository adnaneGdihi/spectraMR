"""The plane queue's record in the run's data provenance, taken from the built objects."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")

import spectramr.data.plane as plane
from spectramr.data.plane.director_build import build_plane_train_loader
from spectramr.data.plane.queue_provenance import sampler_args
from spectramr.infrastructure.logging.provenance import describe_dataloader
from tests.unit.data.plane.test_director_build import (
    N,
    _dataset,
    _queue_config,
    _request,
    settings,
)
from tests.unit.data.plane.test_loader_kwargs import _plan

__all__ = ["settings"]


@pytest.mark.parametrize("workers", [0, 2])
def test_the_run_record_of_the_built_train_loader_holds_the_queue(settings, workers):
    request = _request(settings, _dataset(), queue_config=_queue_config(settings, workers))
    loader = build_plane_train_loader("queue", request, plan=_plan(workers, 0))
    record = describe_dataloader(loader)
    expected = {
        "dp_rank": 0,
        "dp_world": 1,
        "subjects_per_rank": N,
        "start_background": False,
        "queue_length": 8,
        "samples_per_volume": 2,
        "subject_prefetch": loader.dataset.subject_prefetch,
        "shuffle_subjects": loader.dataset.shuffle_subjects,
        "shuffle_patches": loader.dataset.shuffle_patches,
        "sampler": "UniformSampler",
        "sampler_args": {},
        "espirit_maps": None,
        "device_bound": None,
        "persistent_applied": False,
        "prefetch_factor_applied": workers > 0,
    }
    assert {key: record[key] for key in expected} == expected
    assert "incomplete" not in record
    assert record["persistent_reason"] == (
        "threads, not applicable" if workers else "no subject workers (num_workers=0)"
    )
    assert record["prefetch_factor_reason"] == (
        None if workers else "no subject workers (num_workers=0)"
    )


def test_sampler_args_by_the_built_sampler():
    assert sampler_args(plane.UniformSampler(4)) == {}
    assert sampler_args(plane.WeightedSampler(4, "pm")) == {"probability_map": "pm"}
    label = plane.LabelSampler(4, "seg", label_probabilities={0: 1.0, 1: 3.0})
    assert sampler_args(label) == {"label_name": "seg", "label_probabilities": {0: 1.0, 1: 3.0}}
    assert sampler_args(plane.LabelSampler(4, "seg"))["label_probabilities"] is None


def test_the_queue_record_does_not_hide_the_datasets_own_counts(settings):
    class _Counted(plane.SubjectsDataset):
        def provenance_counts(self):
            return {"groups": 4}

    dataset = _Counted(_dataset()._subjects)
    request = _request(settings, dataset, queue_config=_queue_config(settings))
    record = describe_dataloader(build_plane_train_loader("queue", request, plan=_plan()))
    assert record["groups"] == 4 and record["queue_length"] == 8
    assert "incomplete" not in record


def test_a_queue_on_the_device_states_its_bound_and_where_its_maps_are_estimated(settings):
    from types import SimpleNamespace

    from spectramr.data.plane.device_queue import DeviceQueue
    from spectramr.data.plane.queue_provenance import queue_provenance

    request = _request(settings, _dataset(), queue_config=_queue_config(settings, 0))
    queue = build_plane_train_loader("queue", request, plan=_plan(0, 0)).dataset
    queue.slice_maps = SimpleNamespace(provenance=lambda: {"estimated_on": "drawn_slices"})
    assert queue_provenance(queue)["espirit_maps"]["estimated_on"] == "drawn_slices"
    queue.device_visits = DeviceQueue(queue, None, 4, ahead=2)
    record = queue_provenance(queue)
    assert record["espirit_maps"]["estimated_on"] == "whole_volume"
    waiting = 8 + 2 - 2 + 4
    assert record["device_bound"] == {
        "max_patches_waiting": waiting,
        "max_batches": 4,
        "max_patches": waiting + 4 * 4,
        "max_volumes": 4,
    }
