"""Unit tests for ``TorchIOAugmentationFactory``.

Pairs ``src/spectramr/data/chain/augmentation_factory.py``, which had **no**
paired test until this file — which is how the defect below survived.

Until this commit, lines 133-141 of the factory read::

    # =====================================================================
    # 2. Intensity Transforms
    # =====================================================================
    # ... (unchanged) ...

    # =====================================================================
    # 3. MRI-Specific Augmentations
    # =====================================================================
    # ... (rest of methods) ...

A paste-elision marker, committed as production code, in place of the entire
intensity section — while the class docstring three lines above advertised
"Intensity: gamma, contrast, brightness, noise".  167 arms under
``experiments/inprogress/`` set ``enable_gamma`` and 67 set it ``true``; every
one of them got silence.  Nothing was red, because nothing looked.

The census below is the general form of that defect: *a schema flag the factory
ignores*.  Per non-negotiable 15 a detector is only trusted once it has been
watched failing, so each census runs against a planted stub as well as against
the real factory — the ``ignores`` fixtures below are the plants.
"""

from __future__ import annotations

import inspect

import pytest

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.data.chain import augmentation_artifacts, augmentation_factory, augmentation_geometric
from spectramr.data.chain.augmentation_factory import TorchIOAugmentationFactory
from tests.utils.augmentation_coverage import (
    NOT_PER_SAMPLE,
    build_ignoring,
    enable_flags,
    real_build,
    unwired_flags,
)

pytestmark = pytest.mark.usefixtures("plane_draws")



class TestEveryFlagIsWired:
    """The census that would have caught the elision."""

    def test_the_census_found_flags_to_judge(self) -> None:
        """Anti-vacuity: a census over an empty set would pass forever."""
        assert len(enable_flags()) >= 15

    def test_no_enable_flag_is_silently_ignored(self) -> None:
        unwired = unwired_flags(real_build)
        assert unwired == set(NOT_PER_SAMPLE), (
            "augmentation flag(s) exposed by the schema produce no transform:\n  "
            + "\n  ".join(sorted(unwired - set(NOT_PER_SAMPLE)))
            + "\n\nEvery exposed knob must be read and wired (non-negotiable 8). "
            "Either build a transform for it, or add it to NOT_PER_SAMPLE with "
            "the reason it cannot be one."
        )

    def test_no_stale_deferrals(self) -> None:
        """A name in ``NOT_PER_SAMPLE`` that is no longer a schema field, or is
        now wired, would silence a future finding."""
        assert set(NOT_PER_SAMPLE) <= set(enable_flags())
        assert set(NOT_PER_SAMPLE) <= unwired_flags(real_build)


class TestTheCensusActuallyFails:
    """Non-negotiable 15: plant the violation, in each shape it can take."""

    def test_detects_a_single_ignored_flag(self) -> None:
        """Shape 1 — one knob quietly dropped."""
        assert "enable_gamma" in unwired_flags(build_ignoring("enable_gamma"))

    def test_detects_a_whole_ignored_section(self) -> None:
        """Shape 2 — the original defect: an entire block elided."""
        section = (
            "enable_gamma",
            "enable_brightness",
            "enable_contrast",
            "enable_noise",
        )
        assert set(section) <= unwired_flags(build_ignoring(*section))


class TestNoElisionMarkers:
    """A direct regression for the literal defect, not just its general form."""

    MARKERS = ("... (unchanged)", "... (rest of", "# ...")

    @staticmethod
    def _markers_in(text: str) -> list[str]:
        return [m for m in TestNoElisionMarkers.MARKERS if m in text]

    def test_the_matcher_fires_on_the_committed_text(self) -> None:
        """Planted violation: the exact string that shipped."""
        assert self._markers_in("        # ... (unchanged) ...\n")

    def test_factory_source_carries_no_elision_marker(self) -> None:
        source = "".join(
            inspect.getsource(m)
            for m in (augmentation_factory, augmentation_geometric, augmentation_artifacts)
        )
        assert not self._markers_in(source), (
            "paste-elision marker in production source — a section was replaced "
            "by a placeholder comment instead of being written"
        )


class TestComplexGuard:
    """Intensity models are defined on magnitude images only."""

    INTENSITY = (
        "enable_gamma",
        "enable_brightness",
        "enable_contrast",
        "enable_noise",
        "enable_bias_field",
        "enable_rician_noise",
        "enable_motion_blur",
        "enable_blur",
    )

    def test_intensity_transforms_are_skipped_for_kspace(self) -> None:
        config = AugmentationConfigSchema(enabled=True, **dict.fromkeys(self.INTENSITY, True))
        assert TorchIOAugmentationFactory.build(config, dataset_type="kspace") is None

    def test_geometric_transforms_still_build_for_kspace(self) -> None:
        """The guard is scoped to intensity: flip stays available on k-space."""
        config = AugmentationConfigSchema(enabled=True, enable_flip=True)
        result = TorchIOAugmentationFactory.build(config, dataset_type="kspace")
        assert result is not None
        assert [type(t).__name__ for t in result.transforms] == ["RandomFlip"]


class TestGammaIsParameterisedInLogSpace:
    """``gamma_range`` is stated in gamma; TorchIO wants log-gamma."""

    def test_range_is_logged_on_the_way_in(self) -> None:
        import math

        config = AugmentationConfigSchema(enabled=True, enable_gamma=True, gamma_range=(0.5, 2.0))
        result = TorchIOAugmentationFactory.build(config, dataset_type="image")
        gamma = result.transforms[0]
        assert gamma.log_gamma_range == pytest.approx((math.log(0.5), math.log(2.0)))

    def test_disabled_config_returns_none(self) -> None:
        assert (
            TorchIOAugmentationFactory.build(
                AugmentationConfigSchema(enabled=False), dataset_type="image"
            )
            is None
        )


class TestDegradationsSkipTheTarget:
    """Intensity degradations hit ``input`` only; the ground truth stays clean."""

    _DEGRADATIONS = (
        "enable_gamma",
        "enable_brightness",
        "enable_contrast",
        "enable_noise",
        "enable_bias_field",
        "enable_rician_noise",
        "enable_motion_blur",
        "enable_blur",
        "enable_ghosting",
        "enable_spike",
        "enable_anisotropy",
    )

    @staticmethod
    def _subject(x):
        import spectramr.data.plane as tio

        return tio.Subject(
            input=tio.ScalarImage(tensor=x.clone()),
            target=tio.ScalarImage(tensor=x.clone()),
            mri=tio.ScalarImage(tensor=x.clone()),
        )

    @staticmethod
    def _only(flag: str) -> AugmentationConfigSchema:
        off = dict.fromkeys(TestDegradationsSkipTheTarget._DEGRADATIONS, False)
        return AugmentationConfigSchema(enabled=True, probability=1.0, **{**off, flag: True})

    @pytest.mark.parametrize("flag", _DEGRADATIONS)
    def test_target_and_mri_alias_are_untouched(self, flag: str) -> None:
        import torch

        torch.manual_seed(0)
        x = torch.rand(1, 16, 16, 8)
        pipeline = TorchIOAugmentationFactory.build(self._only(flag), dataset_type="nifti_paired")
        assert pipeline is not None
        input_moved = False
        for _ in range(5):  # a single spike draw can land on a no-op coefficient
            out = pipeline(self._subject(x))
            assert torch.equal(out["target"].data, x)
            assert torch.equal(out["mri"].data, x)
            input_moved |= not torch.equal(out["input"].data, x)
        assert input_moved, f"{flag} left the input unchanged"

    def test_spatial_transforms_still_move_the_pair_together(self) -> None:
        import torch

        torch.manual_seed(0)
        x = torch.rand(1, 16, 16, 1)
        cfg = AugmentationConfigSchema(
            enabled=True, probability=1.0, enable_flip=True, prob_flip=1.0, flip_axes=[0, 1]
        )
        out = TorchIOAugmentationFactory.build(cfg, dataset_type="nifti_paired")(self._subject(x))
        assert torch.equal(out["input"].data, out["target"].data)
        assert not torch.equal(out["input"].data, x)

    def test_a_single_image_subject_is_still_degraded(self) -> None:
        import torch

        import spectramr.data.plane as tio

        torch.manual_seed(0)
        x = torch.rand(1, 16, 16, 1)
        out = TorchIOAugmentationFactory.build(self._only("enable_noise"), dataset_type="nifti")(
            tio.Subject(input=tio.ScalarImage(tensor=x.clone()))
        )
        assert not torch.equal(out["input"].data, x)


class TestRetiredForwardOperatorKnobs:
    """The HF-to-ULF forward-operator augmentation is gone; its keys refuse to load."""

    @pytest.mark.parametrize(
        "key, value",
        [
            ("enable_forward_operator", True),
            ("prob_forward_operator", 0.5),
            ("forward_operator_kwargs", {"target_snr_db": 9.0}),
        ],
    )
    def test_each_retired_key_raises_naming_itself(self, key, value) -> None:
        with pytest.raises(ValueError, match=key):
            AugmentationConfigSchema(**{key: value})


def test_factory_b0_distortion_excludes_the_target() -> None:
    from spectramr.config.schemas.augmentation import AugmentationConfigSchema
    from spectramr.data.chain.augmentation_factory import TorchIOAugmentationFactory
    from spectramr.data.plane.project.realistic_degradations import RandomB0Distortion

    cfg = AugmentationConfigSchema(enabled=True, enable_b0_distortion=True, b0_prob=1.0)
    pipeline = TorchIOAugmentationFactory.build(cfg)
    (b0,) = [t for t in pipeline.transforms if isinstance(t, RandomB0Distortion)]
    assert "target" in b0.exclude


@pytest.mark.parametrize("prob", [0.0, 0.7, 1.0])
def test_prob_elastic_reaches_transform(prob: float) -> None:
    import spectramr.data.plane as tio

    cfg = AugmentationConfigSchema(
        enabled=True, enable_elastic_deformation=True, prob_elastic=prob
    )
    pipeline = TorchIOAugmentationFactory.build(cfg, dataset_type="image")
    (elastic,) = [t for t in pipeline.transforms if isinstance(t, tio.RandomElasticDeformation)]
    assert elastic.probability == prob


# One owner of "is this dataset complex k-space" (non-negotiable 17): the factory
# must agree with signal_domain for every family, not only the two spellings it
# used to list.
_DATASET_TYPES = (
    "image",
    "nifti",
    "kspace",
    "kspace_3d",
    "bart_kspace",
    "fastmri_kspace",
    "ismrmrd_kspace",
    "m4raw",
    "fastmri_brain",
    "flow_synthetic",
)


@pytest.mark.parametrize("dataset_type", _DATASET_TYPES)
def test_augmentation_complexity_matches_signal_domain(dataset_type: str) -> None:
    """Rotation is the probe: it is skipped exactly when the data is complex."""
    from spectramr.data.signal_domain import is_kspace_dataset_type

    cfg = AugmentationConfigSchema(enabled=True, enable_rotation=True)
    skipped = TorchIOAugmentationFactory.build(cfg, dataset_type=dataset_type) is None
    assert skipped == is_kspace_dataset_type(dataset_type)


def test_m4raw_counts_as_complex() -> None:
    """M4Raw serves measured k-space, so a magnitude-only artifact must raise on it."""
    cfg = AugmentationConfigSchema(enabled=True, enable_ghosting=True)
    with pytest.raises(ValueError, match="enable_ghosting"):
        TorchIOAugmentationFactory.build(cfg, dataset_type="m4raw")


_ARTIFACT_FLAGS = ("enable_ghosting", "enable_spike", "enable_anisotropy", "enable_b0_distortion")


@pytest.mark.parametrize("flag", _ARTIFACT_FLAGS)
@pytest.mark.parametrize("dataset_type", ["kspace", "bart_kspace"])
def test_artifact_aug_on_complex_raises(flag: str, dataset_type: str) -> None:
    cfg = AugmentationConfigSchema(enabled=True, **{flag: True})
    with pytest.raises(ValueError, match=flag):
        TorchIOAugmentationFactory.build(cfg, dataset_type=dataset_type)


@pytest.mark.parametrize("flag", _ARTIFACT_FLAGS)
def test_artifact_aug_on_image_still_builds(flag: str) -> None:
    cfg = AugmentationConfigSchema(enabled=True, **{flag: True})
    assert TorchIOAugmentationFactory.build(cfg, dataset_type="nifti") is not None


def test_rss_image_collapses_before_augmentation_so_artifacts_build() -> None:
    """32a-type arm: m4raw with the combine before augmentation sees a real magnitude image."""
    cfg = AugmentationConfigSchema(enabled=True, enable_ghosting=True, enable_gamma=True)
    out = TorchIOAugmentationFactory.build(
        cfg, dataset_type="m4raw", coil_processing_mode="rss_image", coil_combine_pending=False
    )
    assert out is not None
    assert {type(t).__name__ for t in out.transforms} >= {"RandomGhosting", "RandomGamma"}


def test_rss_image_deferred_past_masking_stays_complex() -> None:
    cfg = AugmentationConfigSchema(enabled=True, enable_ghosting=True)
    with pytest.raises(ValueError, match="enable_ghosting"):
        TorchIOAugmentationFactory.build(
            cfg, dataset_type="m4raw", coil_processing_mode="rss_image", coil_combine_pending=True
        )


@pytest.mark.parametrize("count", [1, 2])
def test_num_spikes_is_an_exact_count(count: int) -> None:
    """``num_spikes`` places exactly that many spikes on every draw, never fewer."""
    import torch

    import spectramr.data.plane as tio

    config = AugmentationConfigSchema(
        enabled=True, probability=1.0, enable_spike=True, num_spikes=count
    )
    pipeline = TorchIOAugmentationFactory.build(config)
    image = torch.rand(1, 16, 16, 4)
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=image.clone()), target=tio.ScalarImage(tensor=image)
    )
    torch.manual_seed(0)
    for _ in range(20):
        out = pipeline(subject)
        assert len(out.history[-1].spikes_positions["input"]) == count
        assert not torch.equal(out.input.data, image)
