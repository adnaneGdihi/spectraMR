"""The privileged-marker arm masks its input, and the marker is sized from the masked image.

Without ``data.trajectory: cartesian`` the arm's ``undersampling`` block reached no route and
the student trained on fully sampled input. With it, ``rss_image`` is deferred until after the
mask, so ``synthetic_marker`` must still run after the coil combine, on the image ``input``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from spectramr.config.settings import TrainingSettings
import spectramr.data.plane as tio
from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.plane.project.kspace_coil_transforms import CoilCombineTransform
from spectramr.data.plane.project.synthetic_marker import SyntheticMarkerTransform
from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking


ARM = (
    Path(__file__).resolve().parents[3]
    / "experiments/inprogress/spec_tasks/task_method_iii_privileged.yaml"
)


def _index(chain: tio.Compose, cls: type) -> int:
    kinds = [type(t) for t in chain.transforms]
    assert cls in kinds, f"{cls.__name__} missing from {[k.__name__ for k in kinds]}"
    return kinds.index(cls)


@pytest.mark.parametrize("build", ["train", "val"])
def test_mask_then_combine_then_marker(build: str) -> None:
    config = chain_config_from_settings(TrainingSettings.from_yaml(str(ARM)))
    assert config.trajectory_type == "cartesian"
    chain = build_transform_chain(config, build)
    mask = _index(chain, PhysicsInformedMasking)
    combine = _index(chain, CoilCombineTransform)
    if build == "train":
        assert mask < combine < _index(chain, SyntheticMarkerTransform)
    else:
        assert mask < combine


def test_domain_term_is_on_and_fed_by_the_labelled_balancer() -> None:
    settings = TrainingSettings.from_yaml(str(ARM))
    md = settings.data.multi_domain
    assert md.enabled and md.balancing == "domain_labelled"
    assert [d.name for d in md.domains] == ["synthetic", "real"]
    assert md.domains[1].index_path == "data/manifests/m4raw_motion_subset_held_out.json"
    assert settings.training.privileged.delta > 0


def test_the_director_dispatches_the_arm_to_the_labelled_balancer(monkeypatch) -> None:
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    seen: list[str] = []

    def fake_build(self, **_kwargs):
        seen.append(self._config.data.source.index_path)
        # What a real build records for the parent's guard and provenance.
        self.served_records = {"train": [], "val": []}
        self.split_provenance = replace(self.split_provenance, split_hashes={})
        return [{"input": torch.zeros(1, 1, 2, 2)}], None

    monkeypatch.setattr(DataPipelineDirector, "build_dataloaders", fake_build)
    director = DataPipelineDirector(TrainingSettings.from_yaml(str(ARM)))
    balancer = director.build_multi_domain_dataloaders(num_workers=0, pin_memory=False)
    assert type(balancer).__name__ == "MultiDomainLoader"
    assert balancer.strategy == "domain_labelled"
    assert seen == [
        "data/manifests/m4raw_train.json",
        "data/manifests/m4raw_motion_subset_held_out.json",
    ]
    assert next(iter(balancer))["domain_label"].tolist() == [1.0, 0.0]
