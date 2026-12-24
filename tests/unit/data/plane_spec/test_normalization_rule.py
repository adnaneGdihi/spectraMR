"""The plane refuses a non-phase-safe image normaliser on served complex k-space, by name."""

from pathlib import Path

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec import build
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.normalization_rule import checked_chain_config
from spectramr.data.plane_spec.spec import build_plane_spec

_INPROGRESS = Path(__file__).resolve().parents[4] / "experiments" / "inprogress"

#: K-space arms; each test plants ``robust_percentile`` (clamping) with k-space normalisation off.
ARMS = (
    "learnable_acquisition/exp_pilot_8x_brain.yaml",
    "learnable_acquisition/control_m4raw_fixed_8x_unet.yaml",
    "learnable_acquisition/exp_loupe_8x_brain.yaml",
    "spec_tasks/task_2_1_recon_mamba_unet_kspace.yaml",
)


_REFUSED = {
    "normalization_type": "robust_percentile",
    "normalization_kwargs": {"percentile": 0.99},
    "enable_kspace_normalization": False,
}


def _processing(arm: str, tmp_path: Path, **edits) -> TrainingSettings:
    """The arm in the refused shape, then ``edits``, loaded from a copy of its YAML."""
    raw = yaml.safe_load((_INPROGRESS / arm).read_text())
    processing = raw["data"].setdefault("processing", {})
    for key in ("kspace_percentile", "kspace_scale_domain"):
        processing.pop(key, None)
    processing.update({**_REFUSED, **edits})
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(raw))
    return TrainingSettings.from_yaml(path)


def _patch(settings: TrainingSettings) -> dict:
    return build.patches_section(settings, None, ())


@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_is_refused_by_name_as_plane_refused(arm, tmp_path):
    settings = _processing(arm, tmp_path)
    with pytest.raises(PlaneRefused) as refusal:
        checked_chain_config(settings, build.loader_patch(_patch(settings)))
    assert (refusal.value.area, refusal.value.kind) == ("chain", "normalization")
    assert refusal.value.option == "robust_percentile"
    assert "non-phase-safe image normaliser on served complex k-space" in refusal.value.reason
    assert "clamp: false" in refusal.value.reason


@pytest.mark.parametrize("arm", ARMS)
def test_the_whole_plan_refuses_the_arm_as_plane_refused(arm, tmp_path):
    with pytest.raises(PlaneRefused, match="chain:normalization"):
        build_plane_spec(_processing(arm, tmp_path))


@pytest.mark.parametrize("arm", ARMS)
def test_a_clamp_false_pure_divide_is_not_refused_by_this_rule(arm, tmp_path):
    kwargs = {**_REFUSED["normalization_kwargs"], "clamp": False}
    settings = _processing(
        arm, tmp_path, normalization_type="percentile", normalization_kwargs=kwargs
    )
    config = checked_chain_config(settings, build.loader_patch(_patch(settings)))
    assert config.normalization.image.phase_safe


@pytest.mark.parametrize("arm", ARMS)
def test_kspace_normalization_takes_precedence_and_is_not_refused(arm, tmp_path):
    settings = _processing(arm, tmp_path, enable_kspace_normalization=True)
    checked_chain_config(settings, build.loader_patch(_patch(settings)))


@pytest.mark.parametrize("arm", ARMS)
def test_no_image_normalization_is_not_refused(arm, tmp_path):
    settings = _processing(arm, tmp_path, normalization_type="none", normalization_kwargs={})
    checked_chain_config(settings, build.loader_patch(_patch(settings)))


def test_the_rule_decides_through_the_plan_owner():
    from spectramr.data.chain import normalization_plan
    from spectramr.data.plane_spec import normalization_rule

    assert normalization_rule.unsafe_image_normalizer is normalization_plan.unsafe_image_normalizer
