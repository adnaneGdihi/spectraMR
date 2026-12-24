"""The loader boundary refuses a batch whose image or k-space tensors lost the planned precision."""

import pickle
import textwrap

import numpy as np
import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.data import precision
from spectramr.data.collation import CollateStrategyFactory
from spectramr.data.collation.precision_guard import (
    PrecisionGuardedCollate,
    check_batch_precision,
    guard_collate,
)
from spectramr.data.index.manifest_v1 import write_v1
from spectramr.data.plane import collation as plane_collation
from spectramr.data.precision import PrecisionPlan
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)
from tests.utils import h5_fixture as h5fx

F16, F32, F64 = torch.float16, torch.float32, torch.float64
C64, C128 = torch.complex64, torch.complex128


@pytest.fixture(autouse=True)
def _default_plan():
    precision.declare_compute(None)  # a training test earlier in the process may leave one declared
    yield
    precision.configure_precision(PrecisionPlan())


@pytest.mark.parametrize(
    ("mode", "real", "cplx"),
    [("single", F32, C64), ("double", F64, C128), ("half", F16, C64)],
)
def test_planned_dtypes_pass_and_a_reset_names_the_key(mode, real, cplx):
    plan = PrecisionPlan(mode)
    batch = {"input": torch.zeros(2, 1, 4, 4, dtype=real), "kspace": torch.zeros(2, 4, dtype=cplx)}
    check_batch_precision(batch, plan)
    wrong = F64 if real != F64 else F32
    batch["target"] = {"data": torch.zeros(2, 1, 4, 4, dtype=wrong), "affine": torch.eye(4)}
    with pytest.raises(TypeError, match=r"batch\['target'\]"):
        check_batch_precision(batch, plan)


def test_header_mode_none_batches_and_non_data_keys_are_not_checked():
    check_batch_precision({"input": torch.zeros(2, dtype=F16)}, PrecisionPlan("header"))
    check_batch_precision(None, PrecisionPlan("double"))
    batch = {
        "input": torch.zeros(2, dtype=F64),
        "mask": torch.ones(2, dtype=F32),
        "spacing": torch.ones(2, dtype=F32),
        "target": torch.zeros(2, dtype=torch.long),
    }
    check_batch_precision(batch, PrecisionPlan("double"))


def test_the_guard_pickles_carries_its_plan_and_is_not_wrapped_twice():
    precision.configure_precision(PrecisionPlan("double"))
    guard = guard_collate(torch.utils.data.default_collate)
    assert guard.plan == PrecisionPlan("double") and guard_collate(guard) is guard
    restored = pickle.loads(pickle.dumps(guard))
    with pytest.raises(TypeError, match=r"batch\['input'\]"):
        restored([{"input": torch.zeros(2, dtype=F32)}])


def _kspace_settings(tmp_path, mode: str, sampler: str) -> TrainingSettings:
    """Tiny fastMRI-shaped files served by the k-space route, as a training run reads them."""
    rng = np.random.default_rng(0)

    def write(name: str) -> dict:
        ks = rng.standard_normal((1, 2, 16, 16)) + 1j * rng.standard_normal((1, 2, 16, 16))
        with h5fx.File(tmp_path / name, "w") as f:
            f.create_dataset("kspace", data=ks.astype(np.complex64))
            f.create_dataset("reconstruction_rss", data=np.ones((1, 16, 16), np.float32))
        return {"path": name, "subject_id": name, "contrast": "T1"}

    train = [write(f"tr{i}.h5") for i in range(3)]
    write_v1("manifest_from_files", tmp_path, "brain_fastmri", train, tmp_path / "train.json")
    write_v1("manifest_from_files", tmp_path, "brain_fastmri", [write("va.h5")], tmp_path / "val.json")
    path = tmp_path / "config.yaml"
    path.write_text(
        textwrap.dedent(f"""
        config_version: '1.0'
        run: {{seed: 11}}
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: {tmp_path}/logs}}, tensorboard_enabled: false}}
        data:
          dataset_type: kspace
          source:
            root: {tmp_path}
            index_path: {tmp_path}/train.json
            validation_index_path: {tmp_path}/val.json
          sampling: {{patch_size: [16, 16, 1]}}
          loader: {{batch_size: 2}}
          precision: {{mode: {mode}}}
          modes: {{train: {{sampler: {{type: {sampler}}}}}}}
        """)
    )
    return TrainingSettings.from_yaml(str(path))


@pytest.mark.parametrize("sampler", ["full", "uniform"])
@pytest.mark.parametrize(("mode", "held"), [("single", C64), ("double", C128)])
def test_director_loaders_deliver_the_plan_through_the_guard(tmp_path, sampler, mode, held):
    settings = _kspace_settings(tmp_path, mode, sampler)
    train, val = DataPipelineDirector(settings).build_dataloaders(num_workers=0, pin_memory=False)
    for loader in (train, val):
        assert isinstance(loader.collate_fn, plane_collation.PrecisionGuardedCollate)
        batch = next(iter(loader))
        assert {batch[k].dtype for k in ("input", "target", "kspace")} == {held}


@pytest.mark.parametrize("sampler", ["full", "uniform"])
def test_a_collate_step_that_resets_precision_raises_on_the_director_path(
    tmp_path, monkeypatch, sampler
):
    create = plane_collation.create

    def resetting(name, **kwargs):
        strategy = create(name, **kwargs)
        inner = strategy.collate

        def collate(samples):
            batch = inner(samples)
            batch["target"] = batch["target"].to(C64)
            return batch

        strategy.collate = collate
        return strategy

    monkeypatch.setattr(plane_collation, "create", resetting)
    settings = _kspace_settings(tmp_path, "double", sampler)
    train, _ = DataPipelineDirector(settings).build_dataloaders(num_workers=0, pin_memory=False)
    with pytest.raises(TypeError, match=r"batch\['target'\].*complex128.*complex64"):
        next(iter(train))
