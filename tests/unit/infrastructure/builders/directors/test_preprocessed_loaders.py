"""``preprocessed`` through the production loader path, one test per ``data.domain.output``.

YAML -> TrainingSettings -> DataPipelineDirector -> first batch; nothing is patched. CPU only,
no model is built. The k-space artifact uses the ``nifti_to_kspace`` layout ``(S, coils, H, W)``.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane.collation.image import ImageCollateStrategy
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)

SLICES, COILS, SIZE = 2, 2, 16


@pytest.fixture(scope="module")
def preprocessing_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("preprocessed") / "tiny_image"
    (root / "kspace").mkdir(parents=True)
    (root / "rss_pt").mkdir()
    generator = torch.Generator().manual_seed(0)
    for index in range(4):
        kspace = torch.randn(SLICES, COILS, SIZE, SIZE, dtype=torch.complex64, generator=generator)
        torch.save(kspace, root / "kspace" / f"s{index}.pt")
        torch.save(
            torch.rand(1, SIZE, SIZE, SLICES, generator=generator), root / "rss_pt" / f"s{index}.pt"
        )
    return root


def _settings(tmp_path: Path, root: Path, domain: str) -> TrainingSettings:
    cfg = tmp_path / "preprocessed.yaml"
    cfg.write_text(
        textwrap.dedent(f"""
        config_version: '1.0'
        workflow: {{regime: mri_structural, task: reconstruction}}
        run: {{seed: 3}}
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: {tmp_path}/logs}}, tensorboard_enabled: false}}
        data:
          dataset_type: preprocessed
          loader:
            batch_size: 2
          sampling: {{patch_size: [{SIZE}, {SIZE}, 1]}}
          source: {{preprocessing_dir: {root}}}
          domain: {{{domain}}}
        """)
    )
    return TrainingSettings.from_yaml(str(cfg))


def _val_batch(tmp_path: Path, root: Path, domain: str) -> dict:
    _, val_loader = DataPipelineDirector(_settings(tmp_path, root, domain)).build_dataloaders(
        num_workers=0, pin_memory=False, persistent_workers=False, val_only=True
    )
    return next(iter(val_loader))


def test_image_output_serves_the_image_artifact(tmp_path, preprocessing_dir) -> None:
    batch = _val_batch(
        tmp_path,
        preprocessing_dir,
        "output: image, input_artifact: rss_pt, target_artifact: rss_pt",
    )
    assert batch["input"].dtype == torch.float32
    assert tuple(batch["input"].shape[1:]) == (1, SIZE, SIZE, SLICES)


@pytest.mark.parametrize("output", ["kspace", "kspace_complex"])
def test_kspace_outputs_serve_native_complex(tmp_path, preprocessing_dir, output) -> None:
    batch = _val_batch(
        tmp_path,
        preprocessing_dir,
        f"output: {output}, input_artifact: kspace, target_artifact: rss_pt",
    )
    assert batch["input"].dtype == torch.complex64
    assert tuple(batch["input"].shape[1:]) == (COILS, SIZE, SIZE, SLICES)
    assert batch["target"].dtype == torch.float32


def test_kspace_2ch_serves_real_channel_stacked_on_both_loaders(
    tmp_path, preprocessing_dir
) -> None:
    settings = _settings(
        tmp_path,
        preprocessing_dir,
        "output: kspace_2ch, input_artifact: kspace, target_artifact: kspace",
    )
    train_loader, val_loader = DataPipelineDirector(settings).build_dataloaders(
        num_workers=0, pin_memory=False, persistent_workers=False
    )
    train, val = next(iter(train_loader)), next(iter(val_loader))

    # The image collate squeezes the train patches' depth of 1.
    for loader in (train_loader, val_loader):
        assert isinstance(loader.collate_fn.collate.__self__, ImageCollateStrategy)  # precision-guarded
    assert tuple(train["input"].shape) == (2, 2 * COILS, SIZE, SIZE)
    assert tuple(val["input"].shape[1:]) == (2 * COILS, SIZE, SIZE, SLICES)
    for batch in (train, val):
        for key in ("input", "target"):
            assert batch[key].dtype == torch.float32
            assert batch[key].shape[1] == 2 * COILS


def test_graph_output_is_refused_at_load(tmp_path, preprocessing_dir) -> None:
    with pytest.raises(ValidationError, match=r"no model or strategy reads batch\['graph'\]"):
        _settings(tmp_path, preprocessing_dir, "output: graph, input_artifact: rss_pt")


def test_a_kspace_output_without_a_kspace_artifact_raises_at_build(
    tmp_path, preprocessing_dir
) -> None:
    settings = _settings(
        tmp_path,
        preprocessing_dir,
        "output: kspace_2ch, input_artifact: rss_pt, target_artifact: rss_pt",
    )
    with pytest.raises(ValueError, match="needs the k-space artifact"):
        DataPipelineDirector(settings).build_dataloaders(
            num_workers=0, pin_memory=False, persistent_workers=False, val_only=True
        )


def test_kspace_complex_delivers_the_stored_values(tmp_path, preprocessing_dir) -> None:
    batch = _val_batch(
        tmp_path,
        preprocessing_dir,
        "output: kspace_complex, input_artifact: kspace, target_artifact: rss_pt",
    )
    stored = torch.load(
        preprocessing_dir / "kspace" / f"{batch['subject_id'][0]}.pt", weights_only=True
    )

    assert torch.equal(batch["input"][0], stored.permute(1, 2, 3, 0))


def test_the_transform_gates_see_kspace_on_the_preprocessed_route(tmp_path, preprocessing_dir):
    from spectramr.data.chain.chain_config_reader import chain_config_from_settings

    settings = _settings(tmp_path, preprocessing_dir, "output: kspace_2ch, input_artifact: kspace")
    config = chain_config_from_settings(settings)

    assert config.output_domain == "kspace_2ch"
    with pytest.raises(ValueError, match="model a real magnitude image"):
        from spectramr.config.schemas.augmentation import AugmentationConfigSchema
        from spectramr.data.chain.augmentation_factory import TorchIOAugmentationFactory

        TorchIOAugmentationFactory.build(
            AugmentationConfigSchema(enabled=True, enable_ghosting=True),
            dataset_type="preprocessed",
            declared_output=config.output_domain,
        )
