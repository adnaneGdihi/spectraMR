"""``noise_gate`` on a contrast block reaches the chain: mapped to keys, mounted, run, stamped."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from spectramr.config.schemas.data import DataConfigSchema
import spectramr.data.plane as tio
from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.noise_gate_plan import resolve_noise_gate
from spectramr.data.plane_spec.stage_constants import NOISE_GATE_PERCENTILE


_SIDE = 16
_GATED = int(NOISE_GATE_PERCENTILE / 100 * _SIDE * _SIDE)


def _data(
    *,
    input_gate: bool = False,
    target_gate: bool = False,
    mode: str = "ulf_to_hf",
    dataset_type: str = "contrast_aware_paired",
    normalization_type: str = "none",
    **pairing,
) -> DataConfigSchema:
    return DataConfigSchema(
        dataset_type=dataset_type,
        input_contrast={"name": "ULF_64mT", "noise_gate": input_gate},
        target_contrast={"name": "HF_3T", "noise_gate": target_gate},
        pairing={"bidirectional_mode": mode, **pairing},
        processing={"normalization_type": normalization_type},
    )


def _chain(data: DataConfigSchema, role: str) -> tio.Compose:
    return build_transform_chain(chain_config_from_settings(data, patch_size=(_SIDE, _SIDE)), role)


def _names(chain: tio.Compose) -> list[str]:
    return [type(t).__name__ for t in chain.transforms]


def _ramp(offset: float = 0.0) -> torch.Tensor:
    # Distinct positive magnitudes, shuffled so the gated voxels are not one contiguous block.
    values = torch.arange(1, _SIDE * _SIDE + 1, dtype=torch.float32) + offset
    perm = torch.randperm(values.numel(), generator=torch.Generator().manual_seed(0))
    return values[perm].reshape(1, _SIDE, _SIDE, 1)


def _subject() -> tio.Subject:
    return tio.Subject(
        input=tio.ScalarImage(tensor=_ramp()), target=tio.ScalarImage(tensor=_ramp(1000.0))
    )


def _low(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.reshape(-1)
    return flat <= torch.kthvalue(flat, _GATED).values


@pytest.mark.parametrize(
    ("normalization_type", "stage"),
    [("minmax", "RescaleIntensity"), ("percentile", "ImageNormalizationTransform")],
)
@pytest.mark.parametrize("role", ["train", "val"])
def test_a_declared_gate_runs_before_image_normalization(
    role: str, normalization_type: str, stage: str
) -> None:
    names = _names(_chain(_data(input_gate=True, normalization_type=normalization_type), role))
    assert names.index("NoiseGateTransform") + 1 == names.index(stage)


@pytest.mark.parametrize("role", ["train", "val"])
def test_no_gate_is_mounted_when_no_contrast_declares_it(role: str) -> None:
    assert "NoiseGateTransform" not in _names(_chain(_data(), role))




def test_both_keys_are_gated_when_both_contrasts_declare_it() -> None:
    plan = resolve_noise_gate(_data(input_gate=True, target_gate=True))
    assert plan.keys == ("input", "target")
    assert plan.sources == ("data.input_contrast", "data.target_contrast")


@pytest.mark.parametrize("mode", ["hf_to_hf", "ulf_to_ulf"])
def test_an_autoencode_direction_refuses_the_gate(mode: str) -> None:
    with pytest.raises(ValueError, match="feeds one contrast to both keys"):
        resolve_noise_gate(_data(input_gate=True, mode=mode, dataset_type="nifti_paired"))


def test_unpaired_training_under_hf_to_ulf_refuses_the_gate() -> None:
    with pytest.raises(ValueError, match="unpaired"):
        resolve_noise_gate(_data(input_gate=True, mode="hf_to_ulf", unpaired_training=True))


def test_a_kspace_dataset_refuses_the_gate_at_chain_build() -> None:
    with pytest.raises(ValueError, match="clips real magnitudes only"):
        _chain(_data(input_gate=True, dataset_type="m4raw"), "train")


@pytest.mark.parametrize(
    "change",
    [
        {"preserve_complex": True},
        {"keep_measurement": "acquired", "phase_encode_axis": -1},
        {
            "trajectory_type": "cartesian",
            "acceleration": 4,
            "mask_direction": "phase",
            "phase_encode_axis": -1,
        },
        # A pure divide, so the clamping-normalizer refusal does not fire before the gate's.
        {
            "output_domain": "kspace",
            "normalization_type": "percentile",
            "normalization_kwargs": {"clamp": False},
        },
    ],
)
def test_input_holding_kspace_at_the_slot_refuses_the_gate_at_chain_build(change: dict) -> None:
    config = replace(
        chain_config_from_settings(_data(input_gate=True), patch_size=(_SIDE, _SIDE)), **change
    )
    with pytest.raises(ValueError, match="clips real magnitudes only"):
        build_transform_chain(config, "val")


def test_a_complex_input_is_refused_when_the_chain_runs() -> None:
    chain = _chain(_data(input_gate=True), "val")
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=_ramp().to(torch.complex64)),
        target=tio.ScalarImage(tensor=_ramp()),
    )
    with pytest.raises(TypeError, match="defined on real data"):
        chain(subject)


def test_the_run_record_stamps_keys_sources_and_threshold() -> None:
    stamp = resolve_noise_gate(_data(target_gate=True, mode="hf_to_ulf")).provenance()
    assert stamp["applied"] is True
    assert stamp["keys"] == {"input": "data.target_contrast"}
    assert stamp["bidirectional_mode"] == "hf_to_ulf"
    assert stamp["threshold_percentile"] == NOISE_GATE_PERCENTILE
    assert stamp["placement"] == "image_normalize"
    off = resolve_noise_gate(_data()).provenance()
    assert off["applied"] is False and off["keys"] == {}
