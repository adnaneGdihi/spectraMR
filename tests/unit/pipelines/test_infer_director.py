"""Inference through the director: the loader's chains, the strategy's own forward, de-normalized outputs."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from spectramr.config.schemas.adapters import AdaptersConfigSchema
from spectramr.config.schemas.data import DataModesSchema, ModeConfigSchema, ModeOutputSchema
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
from spectramr.pipelines.infer_director import run_infer_through_director
from tests.utils import h5_fixture as h5fx
from tests.utils import nifti_fixture as nii
from tests.utils.manifest_v1 import m4raw_tree

H, W, SLICES = 32, 40, 2
AFFINE = np.diag([1.5, 1.5, 4.0, 1.0])


def _arm_with(tmp_path, adapters: dict):
    from tests.fixtures.self_supervised_batches import (
        load_arm,
        phantom_kspace,
        with_shape,
        without_shift_store,
    )

    def write(path):
        rep = int(path.stem[-2:])
        kspace = np.stack([phantom_kspace(H, W, 4, seed=rep + k) for k in range(SLICES)])
        with h5fx.File(path, "w") as f:
            f.create_dataset("kspace", data=kspace)
            f.create_dataset("affine", data=AFFINE)

    files = [("val", "2022000002", "T1", rep) for rep in (1, 2, 3)]
    inputs = m4raw_tree(tmp_path / "data", files, writer=write)

    config = without_shift_store(with_shape(load_arm("ei_multicoil_m4raw_r4"), (H, W)))
    modes = DataModesSchema(
        infer=ModeConfigSchema(
            input_sampling="acquired",
            output=ModeOutputSchema(format="nifti"),
        )
    )
    data = config.data.model_copy(
        update={
            "modes": modes,
            "source": config.data.source.model_copy(update={"root": str(tmp_path)}),
            "coil_maps_root": None,
            "coil_maps_missing": "estimate",
            # The inference manifest stamps each input's contrast from the arm's declared list.
            "pairing": config.data.pairing.model_copy(update={"contrasts": ["T1"]}),
        }
    )
    config = config.model_copy(
        update={"data": data, "adapters": AdaptersConfigSchema.model_validate(adapters)}
    )
    return config, inputs


@pytest.fixture()
def configured(tmp_path):
    return _arm_with(tmp_path, {"pre_model": [{"name": "rss_coils_to_magnitude"}]})


@pytest.fixture()
def owner_configured(tmp_path):
    """No pre_model: an owning strategy reads the raw-unit k-space itself."""
    return _arm_with(tmp_path, {})


class _Recorder:
    """A per-batch predict that records what the route handed it, and returns ``transform(x)``."""

    def __init__(self, transform=lambda x: x):
        self.transform = transform
        self.inputs: list[torch.Tensor] = []
        self.batches: list[dict] = []

    def __call__(self, x: torch.Tensor, batch) -> torch.Tensor:
        self.inputs.append(x.clone())
        self.batches.append(
            {
                k: batch[k]
                for k in ("kspace_scale", "mask", "input", "file_id", "slice_index")
                if k in batch
            }
        )
        return self.transform(x)


def _count_denormalize(monkeypatch) -> list[tuple[int, ...]]:
    calls: list[tuple[int, ...]] = []
    original = KSpaceNormalizationSpec.denormalize

    def spy(self, kspace, scale, **kwargs):
        calls.append(tuple(kspace.shape))
        return original(self, kspace, scale, **kwargs)

    monkeypatch.setattr(KSpaceNormalizationSpec, "denormalize", spy)
    return calls


def test_pre_model_is_applied_and_each_volume_is_written_with_its_affine(configured, tmp_path):
    config, inputs = configured
    predict = _Recorder()

    result = run_infer_through_director(
        config,
        inputs,
        predict=predict,
        output_dir=tmp_path / "out",
        device=torch.device("cpu"),
    )

    assert result["input_sampling"] == "acquired"
    assert result["pre_model"] == ["RSSCoilsToMagnitude"]
    assert result["num_slices"] == SLICES
    assert predict.inputs and all(x.shape[1] == 1 for x in predict.inputs)

    (out,) = result["outputs"]
    img = nii.load(out)
    assert img.shape == (1, H, W, SLICES)
    assert np.allclose(img.affine, AFFINE)


def test_acquired_input_is_served_without_a_loader_mask(configured, tmp_path):
    """The mask is the file's own acquired lines: no second undersampling is layered on them."""
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    config, inputs = configured
    config = config.model_copy(
        update={"undersampling": AccelerationConfigSchema(base_acceleration=4.0)}
    )
    predict = _Recorder()

    run_infer_through_director(
        config, inputs, predict=predict, output_dir=tmp_path / "out", device=torch.device("cpu")
    )

    assert predict.batches, "the route served no batch"
    for batch in predict.batches:
        (source,) = [p for p in inputs if p.stem == batch["file_id"][0]]
        with h5fx.File(source, "r") as f:
            kspace = np.asarray(f["kspace"][int(batch["slice_index"][0])])  # (C, H, W)
        file_support = np.abs(kspace).sum(axis=0) > 0
        served_support = batch["input"][0].abs().sum(dim=0).numpy() > 0
        assert np.array_equal(served_support, file_support), "a loader mask removed acquired data"
    assert config.undersampling.base_acceleration == 4.0, "the caller's config was edited"


def test_non_owner_output_is_de_normalized_once_per_slice_with_the_loader_scale(
    configured, tmp_path, monkeypatch
):
    config, inputs = configured
    calls = _count_denormalize(monkeypatch)
    predict = _Recorder()

    result = run_infer_through_director(
        config, inputs, predict=predict, output_dir=tmp_path / "out", device=torch.device("cpu")
    )

    assert len(calls) == SLICES, "one inverse per slice: the output, not the input"
    assert result["kspace_denormalized"] is True
    assert result["normalization_owner"] == "loader; inverted by pipeline"
    (out,) = result["outputs"]
    data = nii.load(out).get_fdata()
    for s, (x, batch) in enumerate(zip(predict.inputs, predict.batches, strict=True)):
        scale = float(batch["kspace_scale"].reshape(-1)[0])
        assert scale != pytest.approx(1.0), "the arm must normalize, or the inverse is untested"
        np.testing.assert_allclose(data[0, :, :, s], x[0, 0].numpy() * scale, rtol=1e-5, atol=1e-6)


def test_owner_gets_the_loader_normalized_input_and_its_output_is_not_inverted_twice(
    owner_configured, tmp_path, monkeypatch
):
    config, inputs = owner_configured
    calls = _count_denormalize(monkeypatch)
    predict = _Recorder(transform=lambda x: x * 2.0)

    result = run_infer_through_director(
        config,
        inputs,
        predict=predict,
        output_dir=tmp_path / "out",
        device=torch.device("cpu"),
        owns_normalization=True,
    )

    assert calls == [], "no denormalize->renormalize round trip on the owner's input"
    assert predict.inputs and all(
        torch.equal(x, b["input"]) for x, b in zip(predict.inputs, predict.batches, strict=True)
    ), "the owner reads the loader-normalized input bit for bit"
    assert result["kspace_denormalized"] is False
    assert result["normalization_owner"] == "loader; inverted by strategy"
    (out,) = result["outputs"]
    data = nii.load(out).get_fdata()
    for s, x in enumerate(predict.inputs):
        # The output is written as the strategy returned it: no second scale.
        np.testing.assert_allclose(data[:, :, :, s], x[0].numpy() * 2.0, rtol=1e-5, atol=1e-6)


def test_owner_with_pre_model_raises_before_any_slice(configured, tmp_path):
    config, inputs = configured
    with pytest.raises(ValueError, match="pre_model"):
        run_infer_through_director(
            config,
            inputs,
            predict=_Recorder(),
            output_dir=tmp_path / "out",
            device=torch.device("cpu"),
            owns_normalization=True,
        )


def test_evaluator_observes_the_array_the_writer_saved(configured, tmp_path):
    config, inputs = configured

    class _Evaluator:
        def __init__(self):
            self.seen = []

        def observe(self, *, case_id, prediction, target=None):
            self.seen.append((case_id, prediction))

    evaluator = _Evaluator()
    result = run_infer_through_director(
        config,
        inputs,
        predict=_Recorder(),
        output_dir=tmp_path / "out",
        device=torch.device("cpu"),
        evaluator=evaluator,
    )

    ((case, prediction),) = evaluator.seen
    assert case == "2022000002_T101"
    on_disk = nii.load(result["outputs"][0]).get_fdata()
    np.testing.assert_allclose(prediction.numpy(), on_disk.astype(np.float32), rtol=1e-6)


# ---------------------------------------------------------------------------
# A-D4: on an acquired file the val chain measures the scale on an undersampled input.
# ---------------------------------------------------------------------------

_KSPACE_FILLING = "kspace_filling"


def _kspace_filling_arm(tmp_path, arm: str):
    """``arm`` served ``input_sampling: acquired`` on one undersampled 4-coil phantom group."""
    from pathlib import Path

    from spectramr.config.settings import TrainingSettings
    from tests.fixtures.self_supervised_batches import (
        phantom_kspace,
        with_shape,
        without_shift_store,
    )

    root = Path(__file__).resolve().parents[3] / "experiments" / "inprogress" / _KSPACE_FILLING
    keep = np.zeros(W, dtype=bool)
    keep[::4] = True
    keep[W // 2 - 2 : W // 2 + 2] = True  # R~3.3 with a fully sampled centre
    inputs = []
    for rep in ("01", "02", "03"):
        path = tmp_path / f"2022_T1B{rep}.h5"
        kspace = np.stack([phantom_kspace(H, W, 4, seed=int(rep) + k) for k in range(SLICES)])
        with h5fx.File(path, "w") as f:
            f.create_dataset("kspace", data=kspace * keep)
            f.create_dataset("affine", data=AFFINE)
        inputs.append(path)
    config = without_shift_store(with_shape(TrainingSettings.from_yaml(str(root / arm)), (H, W)))
    modes = DataModesSchema(
        infer=ModeConfigSchema(input_sampling="acquired", output=ModeOutputSchema(format="nifti"))
    )
    data = config.data.model_copy(
        update={
            "modes": modes,
            "source": config.data.source.model_copy(update={"root": str(tmp_path)}),
        }
    )
    return config.model_copy(update={"data": data}), inputs


def test_an_acquired_file_is_refused_where_the_network_reads_the_scale(tmp_path) -> None:
    """C0 (log1p of k/s in the network): the undersampled scale is not the training one."""
    config, inputs = _kspace_filling_arm(tmp_path, "relaunch_c0/experiment_11_c0.yaml")
    predict = _Recorder()
    with pytest.raises(ValueError, match="kspace_scale_domain: acs"):
        run_infer_through_director(
            config,
            inputs,
            predict=predict,
            output_dir=tmp_path / "out",
            device=torch.device("cpu"),
            owns_normalization=True,
        )
    assert not predict.inputs, "refused before any slice reached the model"


# --- model_feed: patch_size decides whether a volume is sliced or fed whole ---------------


def test_a_per_slice_record_is_served_unchanged():
    from spectramr.pipelines.infer_feed import model_feed

    batch = {"input": torch.zeros(1, 1, 4, 5), "slice_index": torch.tensor([3])}
    item, planes, feed = model_feed(batch, (4, 5, 1))
    assert item is batch and planes == [3] and feed == "whole"


def test_a_volume_under_a_2d_patch_is_folded_with_its_grid_fields():
    from spectramr.pipelines.infer_feed import model_feed

    x = torch.randn(1, 1, 4, 5, 3)
    batch = {
        "input": x,
        "mask": torch.randn(1, 1, 4, 5, 3),
        "sensitivity_complex": torch.randn(1, 2, 4, 5, 3, dtype=torch.complex64),
        "kspace_scale": torch.tensor([2.0]),
        "measurement_grid": torch.tensor([[4, 5]]),
        "file_id": ["2022061003_T101"],
    }
    item, planes, feed = model_feed(batch, (4, 5, 1))
    assert feed == "slices" and planes == [0, 1, 2]
    assert item["input"].shape == (3, 1, 4, 5) and item["sensitivity_complex"].shape == (3, 2, 4, 5)
    for d in planes:
        assert torch.equal(item["input"][d], x[0, ..., d])
        assert torch.equal(item["mask"][d], batch["mask"][0, ..., d])
    assert item["kspace_scale"].shape == (3,) and torch.equal(item["measurement_grid"][2], batch["measurement_grid"][0])
    assert item["file_id"] == batch["file_id"] * 3  # one per row, for per-slice draw keys
    assert torch.equal(item["slice_index"], torch.arange(3))


@pytest.mark.parametrize("patch", [(4, 5, 3), (4, 5, 2)], ids=["covering", "smaller"])
def test_a_volume_under_a_3d_patch_is_fed_whole(patch):
    from spectramr.pipelines.infer_feed import model_feed

    batch = {"input": torch.randn(1, 1, 4, 5, 3)}
    item, planes, feed = model_feed(batch, patch)
    assert item is batch and planes == [0, 1, 2] and feed == "whole"


@pytest.mark.parametrize("shape", [(1, 1, 4, 5), (2, 1, 4, 5, 3)], ids=["4d", "batch_of_two"])
def test_neither_a_slice_nor_one_volume_is_refused(shape):
    from spectramr.pipelines.infer_feed import model_feed

    with pytest.raises(ValueError, match="neither a per-slice record nor one"):
        model_feed({"input": torch.zeros(shape)}, (4, 5, 1))


# --- end to end: one (1, 1, H, W, D) k-space volume through the director ------------------

VH, VW, VD = 6, 4, 3


def _kspace_volume_arm(tmp_path, patch: list[int], chunk: int = VD):
    import textwrap

    from spectramr.config.settings import TrainingSettings

    yaml_path = tmp_path / "arm.yaml"
    yaml_path.write_text(
        textwrap.dedent(f"""
        config_version: '1.0'
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: {tmp_path / "logs"}}}, tracking: {{enable_tensorboard: false}}}}
        data:
          dataset_type: kspace
          source: {{root: {tmp_path}}}
          sampling: {{patch_size: {patch}}}
          loader: {{batch_size: 1}}
          pairing: {{contrasts: [T1]}}
          modes:
            infer: {{input_sampling: acquired, output: {{format: nifti}}}}
        validation: {{loader: {{chunk_size: {chunk}}}}}
        """)
    )
    rng = np.random.default_rng(0)
    shape = (VD, 1, VH, VW)
    path = tmp_path / "vol_T1.h5"
    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=(rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64))
        f.create_dataset("affine", data=AFFINE)
    return TrainingSettings.from_yaml(str(yaml_path)), path


def _conv_pair():
    """A 2-D conv and the 3-D conv with the same kernel and no reach across depth."""
    torch.manual_seed(0)
    conv2 = torch.nn.Conv2d(1, 1, 3, padding=1)
    conv3 = torch.nn.Conv3d(1, 1, (3, 3, 1), padding=(1, 1, 0))
    with torch.no_grad():
        conv3.weight.copy_(conv2.weight.unsqueeze(-1))
        conv3.bias.copy_(conv2.bias)
    return conv2, conv3


@pytest.mark.parametrize(
    ("patch", "feed", "rank"),
    [([VH, VW, 1], "slices", 4), ([VH, VW, VD], "whole", 5), ([VH, VW, 2], "whole", 5)],
    ids=["2d_patch", "3d_patch", "3d_patch_smaller_than_the_volume"],
)
def test_patch_size_decides_the_feed_and_the_volume_is_reassembled_depth_last(tmp_path, patch, feed, rank):
    config, path = _kspace_volume_arm(tmp_path, patch)
    conv2, conv3 = _conv_pair()
    seen: list[torch.Tensor] = []

    def predict(x, batch):
        seen.append(x)
        net = conv2 if x.ndim == 4 else conv3
        return net(x.abs())

    result = run_infer_through_director(
        config, [path], predict=predict, output_dir=tmp_path / "out", device=torch.device("cpu")
    )

    assert result["volume_feed"] == [feed] and result["num_slices"] == VD
    (x,) = seen  # one batched forward per volume, never a loop over slices
    assert x.ndim == rank
    volume = x if rank == 5 else x.permute(1, 2, 3, 0).unsqueeze(0)  # back to (1, C, H, W, D)
    per_slice = torch.stack([conv2(volume[..., d].abs())[0] for d in range(VD)], dim=-1)
    written = nii.load(result["outputs"][0]).get_fdata()
    assert written.shape == (1, VH, VW, VD)
    assert np.allclose(written, per_slice.detach().numpy(), atol=1e-5)


# ---------------------------------------------------------------------------
# U9: the OOD gate scores every slice and an abstained volume is never written.
# ---------------------------------------------------------------------------


def _gated_run(owner_configured, tmp_path, monkeypatch, gain: float, on_reject: str):
    from spectramr.data.measurement_fields import Measurement
    from spectramr.infrastructure.calibration.ood_gate import ConformalOODGate
    from spectramr.infrastructure.calibration.ood_gate_runtime import OODGateRuntime

    def _kept(batch, context):  # the fixture's loader keeps no measurement: y is its own input
        y = batch["input"]
        return Measurement(y=y, mask=torch.ones(1), maps=y)

    monkeypatch.setattr("spectramr.infrastructure.calibration.ood_gate_runtime.require_measurement", _kept)
    monkeypatch.setattr(
        "spectramr.infrastructure.calibration.ood_gate_runtime.interleaved_to_complex", lambda o: o
    )
    gate = ConformalOODGate(0.1, None).fit(torch.linspace(0.01, 0.05, 30, dtype=torch.float64), None)
    runtime = OODGateRuntime(gate, on_reject)
    config, inputs = owner_configured
    result = run_infer_through_director(
        config,
        inputs,
        predict=_Recorder(lambda x: x * gain),
        output_dir=tmp_path / "out",
        device=torch.device("cpu"),
        gate=runtime,
    )
    return result, tmp_path / "out"


def test_gate_accepts_a_consistent_volume_and_writes_it(owner_configured, tmp_path, monkeypatch):
    result, out = _gated_run(owner_configured, tmp_path, monkeypatch, 1.0, "abstain")
    assert result["ood_gate"]["actions"] == {"model": 1} and len(result["outputs"]) == 1
    assert (out / "ood_gate_decisions.json").exists()


def test_abstain_writes_no_volume_but_records_the_decision(owner_configured, tmp_path, monkeypatch):
    result, out = _gated_run(owner_configured, tmp_path, monkeypatch, 1.5, "abstain")
    assert result["outputs"] == [] and result["num_volumes"] == 0
    assert result["ood_gate"]["actions"] == {"abstained": 1}
    assert json.loads((out / "ood_gate_decisions.json").read_text())[0]["action"] == "abstained"


def test_flag_only_writes_the_rejected_volume(owner_configured, tmp_path, monkeypatch):
    result, _ = _gated_run(owner_configured, tmp_path, monkeypatch, 1.5, "flag_only")
    assert len(result["outputs"]) == 1 and result["ood_gate"]["actions"] == {"flagged": 1}


def test_no_gate_stamps_present_false(configured, tmp_path):
    config, inputs = configured
    result = run_infer_through_director(
        config, inputs, predict=_Recorder(), output_dir=tmp_path / "out", device=torch.device("cpu")
    )
    assert result["ood_gate"] == {"present": False}
    assert len(result["data_plane"]["plane_spec_digest"]) == 64


def test_gated_route_refuses_a_batch_without_file_id_naming_the_dataset():
    from spectramr.data.file_identity import MissingFileIdError
    from spectramr.pipelines.infer_feed import volume_id as _volume_id

    batch = {"source_path": ["a.h5"]}
    with pytest.raises(MissingFileIdError, match=r"dataset 'fastmri'.*OOD-gate volume scoring"):
        _volume_id(batch, gated=True, dataset="fastmri")
    assert _volume_id({"file_id": ["v1"], **batch}, gated=True, dataset="fastmri") == "v1"


def test_gated_infer_without_file_id_is_refused_end_to_end(owner_configured, tmp_path, monkeypatch):
    from spectramr.data.file_identity import MissingFileIdError
    from spectramr.data.plane import SubjectsLoader

    orig = SubjectsLoader.__iter__

    def _strip(self):
        for b in orig(self):
            b.pop("file_id", None)
            yield b

    monkeypatch.setattr(SubjectsLoader, "__iter__", _strip)
    with pytest.raises(MissingFileIdError, match="dataset '"):
        _gated_run(owner_configured, tmp_path, monkeypatch, 1.0, "abstain")


def test_the_sliced_and_the_whole_volume_runs_write_the_same_volume(tmp_path):
    conv2, conv3 = _conv_pair()
    written = []
    for patch, net in (([VH, VW, 1], conv2), ([VH, VW, VD], conv3)):
        root = tmp_path / str(patch[2])
        root.mkdir()
        config, path = _kspace_volume_arm(root, patch)
        result = run_infer_through_director(
            config,
            [path],
            predict=lambda x, batch, net=net: net(x.abs()),
            output_dir=root / "out",
            device=torch.device("cpu"),
        )
        written.append(nii.load(result["outputs"][0]).get_fdata())
    assert np.allclose(written[0], written[1], atol=1e-5)


@pytest.mark.parametrize("chunk", [1, 2])
def test_a_sliced_volume_is_fed_in_chunks_and_writes_the_unchunked_volume(tmp_path, chunk):
    conv2, _ = _conv_pair()
    written, calls = [], []
    for size in (VD, chunk):
        root = tmp_path / f"chunk{size}"
        root.mkdir()
        config, path = _kspace_volume_arm(root, [VH, VW, 1], chunk=size)
        rows: list[int] = []
        result = run_infer_through_director(
            config,
            [path],
            predict=lambda x, batch, rows=rows: rows.append(x.shape[0]) or conv2(x.abs()),
            output_dir=root / "out",
            device=torch.device("cpu"),
        )
        written.append(nii.load(result["outputs"][0]).get_fdata())
        calls.append(rows)
        assert result["chunk_size"] == size
    assert calls[0] == [VD] and max(calls[1]) <= chunk and sum(calls[1]) == VD
    # Batched conv kernels may round differently per row count: float32 parity, not bitwise.
    assert np.allclose(written[0], written[1], rtol=0, atol=1e-6)


def _rows_with_distinct_ranges(depth: int = 5) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(depth, 1, 4, 4, generator=gen)
    # Per-row offset and scale, some rows wholly positive, so a joint statistic would differ.
    return x * torch.arange(1, depth + 1).view(-1, 1, 1, 1) + torch.tensor(
        [3.0, -2.0, 0.0, 5.0, -4.0][:depth]
    ).view(-1, 1, 1, 1)


@pytest.mark.parametrize("strategy_name", ["physics_driven", "disentangled"])
def test_a_normalizing_strategy_writes_the_same_rows_for_every_chunk_size(strategy_name):
    from spectramr.core.volume_layout import VolumeFeed
    from spectramr.infrastructure.inference.disentangled_inference_strategy import (
        DisentangledInferenceStrategy,
    )
    from spectramr.infrastructure.inference.physics_driven_inference_strategy import (
        PhysicsDrivenInferenceStrategy,
    )
    from spectramr.pipelines.infer_feed import row_chunks as _row_chunks

    if strategy_name == "physics_driven":
        strategy = object.__new__(PhysicsDrivenInferenceStrategy)
        strategy.physics_config = {}
    else:
        strategy = object.__new__(DisentangledInferenceStrategy)
        strategy.disentangled_config = {}
    x = _rows_with_distinct_ranges()
    depth = x.shape[0]
    item = {"input": x, "kspace_scale": torch.ones(depth), "file_id": "v"}
    written = {}
    for chunk in (1, 2, 3, depth):
        out = [
            strategy.postprocess_output(rows["input"])[0]
            for rows, _ in _row_chunks(item, list(range(depth)), VolumeFeed.SLICES, chunk)
        ]
        written[chunk] = torch.cat(out)
    for chunk in (2, 3, depth):
        assert torch.equal(written[chunk], written[1]), chunk


@pytest.mark.parametrize(
    "mode",
    ["half", "single"],
)
def test_half_precision_is_refused_once_the_loader_applies_it(owner_configured, tmp_path, mode):
    """The refusal reads the plan the loader build configured, so it fires only under half."""
    from spectramr.data import precision

    config, inputs = owner_configured
    data = config.data.model_copy(
        update={"precision": config.data.precision.model_copy(update={"mode": mode})}
    )
    config = config.model_copy(update={"data": data})
    try:
        run = lambda: run_infer_through_director(  # noqa: E731
            config, inputs, predict=_Recorder(), output_dir=tmp_path / "out", device="cpu"
        )
        if mode == "half":
            with pytest.raises(RuntimeError, match=r"inference \(spectramr infer\)"):
                run()
        else:
            assert run()["num_slices"] > 0
    finally:
        precision.configure_precision(precision.PrecisionPlan())


def _with_prefetch(config, depth: int):
    loader = config.validation.loader.model_copy(update={"device_prefetch": depth})
    validation = config.validation.model_copy(update={"loader": loader})
    return config.model_copy(update={"validation": validation})


def _spy_feed(monkeypatch, wrap: bool):
    import spectramr.pipelines.infer_director as director

    calls: list[dict] = []
    real = director.open_feed

    def spy(iterator, device, depth, **kwargs):
        call = {"iterator": iterator, "depth": depth, "closed": False, **kwargs}
        calls.append(call)
        if not wrap:
            return real(iterator, device, depth, **kwargs)

        def feed():
            try:
                yield from iterator
            finally:
                call["closed"] = True

        return feed()

    monkeypatch.setattr(director, "open_feed", spy)
    return calls


def test_the_default_feed_reads_the_loader_and_is_stamped(configured, tmp_path, monkeypatch):
    config, inputs = configured
    calls = _spy_feed(monkeypatch, wrap=False)
    result = run_infer_through_director(
        config, inputs, predict=_Recorder(), output_dir=tmp_path / "out", device=torch.device("cpu")
    )
    (call,) = calls
    assert call["depth"] == 0 and call["iterator"] is call["owner"]
    assert result["device_prefetch"] == 0


def test_a_prefetching_infer_on_cpu_raises_naming_the_knob(configured, tmp_path):
    config, inputs = configured
    with pytest.raises(ValueError, match=r"validation\.loader\.device_prefetch=2"):
        run_infer_through_director(
            _with_prefetch(config, 2),
            inputs,
            predict=_Recorder(),
            output_dir=tmp_path / "out",
            device=torch.device("cpu"),
        )


def test_a_prefetching_infer_reads_one_feed_owned_by_the_loader_and_closes_it(
    configured, tmp_path, monkeypatch
):
    config, inputs = configured
    reference = run_infer_through_director(
        config, inputs, predict=_Recorder(), output_dir=tmp_path / "ref", device=torch.device("cpu")
    )
    calls = _spy_feed(monkeypatch, wrap=True)
    result = run_infer_through_director(
        _with_prefetch(config, 2),
        inputs,
        predict=_Recorder(),
        output_dir=tmp_path / "out",
        device=torch.device("cpu"),
    )
    (call,) = calls
    assert call["depth"] == 2 and call["knob"] == "validation.loader.device_prefetch"
    assert call["owner"] is not None and call["iterator"] is call["owner"]
    assert call["closed"] and result["device_prefetch"] == 2
    assert np.array_equal(
        nii.load(result["outputs"][0]).get_fdata(), nii.load(reference["outputs"][0]).get_fdata()
    )


def test_inference_reads_a_plane_loader_and_stamps_the_plane_spec(configured, tmp_path, monkeypatch):
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    built: list[tuple[DataPipelineDirector, object]] = []
    real = DataPipelineDirector.build_dataloaders

    def spy(self, *args, **kwargs):
        loaders = real(self, *args, **kwargs)
        built.append((self, loaders[1]))
        return loaders

    monkeypatch.setattr(DataPipelineDirector, "build_dataloaders", spy)
    config, inputs = configured
    result = run_infer_through_director(
        config, inputs, predict=_Recorder(), output_dir=tmp_path / "out", device=torch.device("cpu")
    )

    ((director, loader),) = built
    assert type(loader).__module__.startswith("spectramr.data.plane."), type(loader)
    assert [w["kind"] for w in director.plane_spec.writers] == ["nifti"]
    assert result["data_plane"] == director.split_provenance.plane
    assert result["data_plane"]["plane_spec_digest"] == director.plane_spec.digest()
    assert len(result["outputs"]) == 1


def test_a_grid_sampler_is_refused_because_infer_feeds_whole_volumes(tmp_path) -> None:
    from types import SimpleNamespace

    from spectramr.config.schemas.data import ModeSamplerSchema

    infer = ModeConfigSchema(
        input_sampling="acquired", sampler=ModeSamplerSchema(type="grid"), output=None
    )
    config = SimpleNamespace(data=SimpleNamespace(modes=DataModesSchema(infer=infer)))
    with pytest.raises(ValueError, match=r"sampler\.type: grid is not served"):
        run_infer_through_director(
            config,
            [],
            predict=lambda x, _batch: x,
            output_dir=tmp_path / "out",
            device=torch.device("cpu"),
        )
