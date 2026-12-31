"""``build_mixed_dataloaders``: the real side's own director, the joint split guard, the stamp."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Dataset

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.enums import SplitRole
from spectramr.config.schemas.run import RunConfigSchema
from spectramr.data.plane.loader import SubjectsLoader
from spectramr.data.plane.mixed_loader import MixedLoader
from spectramr.data.splits.split_guard import SplitLeakError
from spectramr.data.splits.split_provenance import SplitProvenance
from spectramr.infrastructure.builders.context import BuilderContext
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from spectramr.infrastructure.builders.directors.mixed import kind_settings

REAL = {"dataset_type": "m4raw", "loader": {"batch_size": 2}, "domain": {"target_channels": 8}}


class _Run(SimpleNamespace):
    def model_copy(self, update):
        return _Run(**{**vars(self), **update})


class _Items(Dataset):
    def __len__(self):
        return 12

    def __getitem__(self, index):
        return {"input": torch.zeros(1)}


def _record(subject):
    return {"subject_id": subject, "file_id": f"{subject}_T1", "path": f"/x/{subject}_T1.h5"}


@pytest.fixture
def build(monkeypatch):
    """The mixed build over stand-in loaders; the arguments are the real side's subjects."""
    seen = []

    def run(train=("r1", "r2"), val=("r3",), validate_real=False):
        subjects = {"scanner_twin": (("s1", "s2"), ("s3",)), "m4raw": (train, val)}

        def fake(self, **kw):
            route = self._config.data.dataset_type
            seen.append((route, self.device, kw))
            sides = zip(("train", "val"), subjects[route], strict=True)
            self.served_records = {k: [_record(s) for s in v] for k, v in sides}
            self.split_provenance = SplitProvenance(dataset_route={"route": route})
            self.worker_decisions = {"train": route}
            loader = SubjectsLoader(_Items(), batch_size=2, shuffle=True)
            side = "simulated val" if route == "scanner_twin" else "m4raw val"
            return loader, None if kw.get("train_only") else side

        monkeypatch.setattr(DataPipelineDirector, "build_dataloaders", fake)
        data = DataConfigSchema(
            dataset_type="scanner_twin",
            loader={"batch_size": 2},
            domain={"output": "kspace", "target_channels": 8},
            mixed={"real_share": 0.25, "real": REAL, "validate_real": validate_real},
        )
        config = _Run(data=data, run=RunConfigSchema(seed=3))
        director = DataPipelineDirector(BuilderContext(config=config, device="the device"))
        return director, director.build_mixed_dataloaders(num_workers=5), seen

    return run


def test_each_side_is_built_by_a_director_on_the_run_device(build):
    director, (train, val), seen = build()
    assert isinstance(train, MixedLoader) and val == "simulated val"
    assert [(route, device) for route, device, _ in seen] == [
        ("scanner_twin", "the device"),
        ("m4raw", "the device"),
    ]
    assert seen[0][2] == {"num_workers": 5, "split_role": SplitRole.TRAINING}
    assert seen[1][2]["train_only"] is True and "num_workers" not in seen[1][2]
    stamp = director.split_provenance.to_json()["mixed"]
    assert stamp["batches_per_epoch"] == {"simulated": 6, "real": 2}
    assert stamp["realised_real_share"] == 0.25
    assert set(stamp["input_scale"]) == {"simulated", "real"}
    assert stamp["split_hashes"]["train"]["n_identities"] == 4
    assert stamp["real"]["dataset_route"] == {"route": "m4raw"}
    assert director.worker_decisions["train_real"] == "m4raw"


def test_validate_real_builds_the_real_validation_loader(build):
    director, _, seen = build(validate_real=True)
    assert director.real_val_loader == "m4raw val"
    assert seen[1][2]["train_only"] is False
    assert director.split_provenance.to_json()["mixed"]["validate_real"] is True
    off, _, _ = build()
    assert off.real_val_loader is None


@pytest.mark.parametrize("sides", [{"train": ("r1", "s3")}, {"val": ("r1",)}, {"val": ("s1",)}])
def test_a_person_on_both_sides_of_the_split_is_refused(build, sides):
    with pytest.raises(SplitLeakError):
        build(**sides)


def test_the_side_is_unscheduled_items_of_the_other_kind():
    twin = ScannerTwinConfigSchema.model_validate(
        {
            "item": "stack", "neighbor_slices": 1, "item_mix": {"session": 0.5},
            "patients": ["brain/healthy"],
            "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}},
            "protocol_of": {"brain": ["t1w", "pdw"]},
        }
    )  # fmt: skip
    side = kind_settings(_Run(data=_Run(scanner_twin=twin)), "session").data.scanner_twin
    assert (side.item, side.item_mix, side.neighbor_slices, side.drawn_side) == (
        "session", None, None, True,
    )  # fmt: skip
    assert twin.item == "stack" and not twin.drawn_side
