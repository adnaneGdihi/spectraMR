"""``spectramr infer`` from each committed arm that takes scanner files: its own YAML, small model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import spectramr_io as sio
import torch
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.data.readers import read
from spectramr.data.readers.volume_geometry import shape_and_affine
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from spectramr.infrastructure.inference.inference_factory import InferenceStrategyFactory
from spectramr.infrastructure.training.utils.domain_inference import infer_output_domain
from spectramr.pipelines.infer import run_inference_pipeline
from spectramr.pipelines.infer_model import LoadedModel
from tests.unit.data.builders import _dicom_study as made
from tests.unit.data.scan_import import _scans as scans
from tests.utils import nifti_fixture as nii

ROOT = Path(__file__).parents[3]
DICOM_ARM = "docs/examples/ulf_paired_b_ref_nafnet_dicom.yaml"


def _infer(name: str, tmp_path: Path, source: Path, **model_kwargs) -> dict:
    """The pipeline on the arm as committed, with a smaller model and its logs in ``tmp_path``."""
    from spectramr.infrastructure.training.builders.model_builder import ModelBuilder

    arm = yaml.safe_load((ROOT / name).read_text())
    arm["model"]["model_kwargs"].update(model_kwargs)
    arm["logging"].setdefault("sinks", {})["dir"] = str(tmp_path / "logs")
    (tmp_path / "arm.yaml").write_text(yaml.safe_dump(arm))
    config = TrainingSettings.from_yaml(str(tmp_path / "arm.yaml"))
    cpu, paradigm, weights = torch.device("cpu"), "reconstruction", tmp_path / "best.pt"
    model = ModelBuilder(config, cpu).build_generator().validate().build()["generator"]
    strategy = InferenceStrategyFactory.create(
        model,
        cpu,
        config.model_dump(),
        strategy_type=paradigm,
        output_domain=infer_output_domain(config),
    )
    loaded = LoadedModel(config, weights, model, strategy, None, paradigm, False)
    return run_inference_pipeline(
        None, weights, source, tmp_path / "out", device="cpu", settings=config, loaded=loaded
    )


def test_the_dicom_arm_writes_a_series_for_a_dicom_folder(tmp_path):
    source = made.series(tmp_path / "scan", 1, shape=(132, 128), slices=3)
    (out,) = _infer(DICOM_ARM, tmp_path, source, width=4)["outputs"]
    given, written = read(source), read(Path(out))
    assert written.array.shape == given.array.shape
    np.testing.assert_allclose(written.attrs["affine"], given.attrs["affine"], atol=1e-5)  # ty: ignore[no-matching-overload]


def _loaders(tmp_path: Path, name: str, **source) -> tuple:
    """Training and validation of an arm as committed, on four subjects in the main process."""
    arm = yaml.safe_load((ROOT / name).read_text())
    arm["data"]["source"].update(source)
    arm["data"]["staging"]["root"] = str(tmp_path / "stage")
    arm["data"].update(
        enable_test_split=False, split={"type": "random", "validation_fraction": 0.25}
    )
    arm["data"].pop("test_split")
    (tmp_path / "arm.yaml").write_text(yaml.safe_dump(arm))
    config = TrainingSettings.from_yaml(str(tmp_path / "arm.yaml"))
    return DataPipelineDirector(config, torch.device("cpu")).build_dataloaders(
        num_workers=0, persistent_workers=False
    )


def _by_subject(loaders) -> dict[str, list]:
    """The slices of both sides: the manifest decides which subject validates, so sides differ."""
    found: dict[str, list] = {}
    for loader in loaders:
        for item in (loader.dataset[i] for i in range(len(loader.dataset))):
            found.setdefault(str(item["subject_id"]), []).append(item)
    return found


def test_the_dicom_arm_serves_what_its_baseline_serves_for_the_same_volumes(tmp_path):
    root = made.study(tmp_path / "study", shape=(132, 128), slices=3)
    pairs = made.paired_manifest(root, tmp_path / "dicom.json")
    rows = []
    for n in range(4):
        folder, row = root / f"sub{n}" / "T1", {"subject_id": f"sub{n}", "contrast": "T1w_64mT"}
        for key, echo in (("path", 2), ("target_path", 1)):
            row[key] = f"nifti/sub{n}_{echo}.nii.gz"
            (tmp_path / "nifti").mkdir(exist_ok=True)
            affine = shape_and_affine(folder, f"echo{echo}")[1]
            image = nii.Nifti1Image(made.stored(folder, 10.0 * echo), affine)
            nii.save(image, str(tmp_path / row[key]))
        rows.append({**row, "target_contrast": "acq-highres_T1w_3T", "pairing_status": "paired"})
    nifti = tmp_path / "nifti.json"
    sio.manifest_from_pairs(str(tmp_path), "ulf_paired_64mt_3t", rows, out=str(nifti))
    dicom = _loaders(tmp_path, DICOM_ARM, root=str(root), paired_manifest_path=str(pairs))
    base = _loaders(
        tmp_path, "experiments/inprogress/ulf_paired_restoration/ulf_paired_b_ref_nafnet.yaml",
        root=str(tmp_path), paired_manifest_path=str(nifti),
    )  # fmt: skip
    ours, theirs = _by_subject(dicom), _by_subject(base)
    assert [len(loader.dataset) for loader in dicom] == [9, 3] == [len(x.dataset) for x in base]
    assert sorted(ours) == sorted(theirs) == [f"sub{n}" for n in range(4)]
    for subject, slices in ours.items():
        for a, b in zip(slices, theirs[subject], strict=True):
            for key in ("input", "target"):
                assert a[key].data.shape == (1, 128, 132, 1) and a[key].data.max() > 0.9
                torch.testing.assert_close(a[key].data, b[key].data, rtol=1e-6, atol=1e-6)


def test_the_raw_arm_reconstructs_a_raw_file(tmp_path):
    source = scans.write_ismrmrd(tmp_path, scans.kspace(ny=256, nx=264))
    name = "docs/examples/vendor_raw_unet_4x.yaml"
    (out,) = _infer(name, tmp_path, source, base_channels=4)["outputs"]
    assert read(Path(out)).array.shape[-3:] == (256, 264, scans.SLICES)
