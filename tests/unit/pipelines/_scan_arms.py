"""A small inference arm from a YAML, run through the director with a stand-in model."""

from __future__ import annotations

import gzip
import textwrap
from pathlib import Path

import torch

from spectramr.config.settings import TrainingSettings
from spectramr.pipelines.infer_director import run_infer_through_director


def arm(tmp_path: Path, data: str, output: str = "{format: dicom}", patch=(6, 5, 1)):
    path = tmp_path / "arm.yaml"
    path.write_text(
        textwrap.dedent(f"""
        config_version: '1.0'
        model: {{model_type: standard_unet, in_channels: 1, out_channels: 1}}
        training: {{training_mode: reconstruction, epochs: 1}}
        optimization: {{optimizer: {{type: adam, learning_rate: 0.001}}}}
        logging: {{sinks: {{dir: {tmp_path / "logs"}}}, tracking: {{enable_tensorboard: false}}}}
        data:
          source: {{root: {tmp_path}}}
          sampling: {{patch_size: {list(patch)}}}
          loader: {{batch_size: 1}}
          modes:
            infer: {{input_sampling: acquired, output: {output}}}
        """)
        + textwrap.indent(textwrap.dedent(data), "  ")
        + "validation: {loader: {chunk_size: 3}}\n"
    )
    return TrainingSettings.from_yaml(str(path))


def infer(config, inputs, out, predict=lambda x, batch: 2.0 * x, device="cpu"):
    return run_infer_through_director(
        config, inputs, predict=predict, output_dir=out, device=torch.device(device)
    )


def text_of(path: Path) -> str:
    """The bytes of a file as text, unpacked when it is a ``.gz``."""
    raw = path.read_bytes()
    return (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("latin-1")
