"""Unit tests for the transform chain (Phase T1).

Tests the TransformChainConfig dataclass and build_transform_chain
for correct transform pipeline composition.
"""

import dataclasses
import re
from typing import get_args

import pytest

from spectramr.config.schemas.data import CoilsConfigSchema
from spectramr.config.schemas.seeds import RunSeedsSchema
import spectramr.data.plane as tio
from spectramr.data.normalization.strategy import IMPLEMENTED_NORMALIZATION_TYPES
from spectramr.data.chain import chain_layout_steps, chain_plan, chain_steps, physics_stage
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_config_reader import (
    chain_config_from_settings,
    chain_config_from_training_config,
)
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.stages import StagePlacement
from tests.utils.data_config_stub import DataConfigStub

pytestmark = pytest.mark.usefixtures("plane_draws")


_DECLARED = StagePlacement.DECLARED


class TestTransformChainConfig:
    """Tests for TransformChainConfig dataclass."""

    def test_default_construction(self):
        """Test that default config is valid."""
        config = TransformChainConfig()
        assert config.patch_size == (320, 320)
        assert config.standardization_mode == "smart"
        assert config.trajectory_type is None
        assert config.normalize_kspace is False
        assert config.normalize_images is False
        assert config.enable_graph_encoding is False

    def test_custom_patch_size(self):
        """Test with custom patch size."""
        config = TransformChainConfig(patch_size=(512, 512, 64))
        assert config.patch_size == (512, 512, 64)

    def test_trajectory_types(self):
        """Test valid trajectory types."""
        for traj in ["cartesian", "radial", "spiral", "golden_angle", "epi"]:
            config = TransformChainConfig(trajectory_type=traj)
            assert config.trajectory_type == traj

    def test_invalid_trajectory_type_raises(self):
        """An unknown trajectory type must RAISE (#1097).

        This test previously asserted the opposite — "should not raise, just warn" —
        and that warning is exactly what let `trajectory: spiralll` train on Cartesian
        physics while the YAML claimed a spiral. `data.trajectory` is typed
        `str | None` rather than a closed enum, so schema validation cannot catch the
        typo; `__post_init__` is the only place it can be caught (CLAUDE.md #9).
        """
        with pytest.raises(ValueError, match="Unknown trajectory_type"):
            TransformChainConfig(trajectory_type="invalid")

    def test_the_invalid_trajectory_error_names_the_accepted_set(self):
        """A rejection that does not say what IS accepted just moves the guesswork."""
        with pytest.raises(ValueError) as exc:
            TransformChainConfig(trajectory_type="spiralll")  # plausible typo
        for expected in ("cartesian", "radial", "spiral", "golden_angle", "epi"):
            assert expected in str(exc.value)

    def test_the_accepted_set_is_the_shared_constant_not_a_copy(self):
        """The whole bug was two lists that drifted. If this module ever re-inlines
        its own tuple, the accept-set can silently outgrow the routed set again."""
        from spectramr.infrastructure.physics.trajectories import TRAJECTORY_TYPES

        for traj in TRAJECTORY_TYPES:
            assert TransformChainConfig(trajectory_type=traj).trajectory_type == traj

    def test_standardization_modes(self):
        """Test valid standardization modes."""
        for mode in ["smart", "strict", "none"]:
            config = TransformChainConfig(standardization_mode=mode)
            assert config.standardization_mode == mode

    def test_invalid_standardization_mode(self):
        """Test that invalid standardization mode raises error."""
        with pytest.raises(ValueError, match="standardization_mode"):
            TransformChainConfig(standardization_mode="invalid")

    def test_invalid_patch_size(self):
        """Test that invalid patch size raises error."""
        with pytest.raises(ValueError, match="patch_size"):
            TransformChainConfig(patch_size=())

        with pytest.raises(ValueError, match="patch_size"):
            TransformChainConfig(patch_size=None)

    def test_invalid_kspace_percentile(self):
        """Test that invalid kspace_percentile raises error."""
        with pytest.raises(ValueError, match="kspace_percentile"):
            TransformChainConfig(kspace_percentile=0)

        with pytest.raises(ValueError, match="kspace_percentile"):
            TransformChainConfig(kspace_percentile=1.5)

    def test_from_training_config_minimal(self):
        """Test from_training_config with minimal config object."""

        config = chain_config_from_training_config(
            DataConfigStub(
                patch_size=(256, 256),
                acceleration=None,
            )
        )
        assert config.patch_size == (256, 256)

    def test_from_training_config_full(self):
        """Test from_training_config with full config object."""

        class AccelConfig:
            base_acceleration = 4.0
            max_acceleration = 8.0
            center_fraction = 0.1

        config = chain_config_from_training_config(
            DataConfigStub(
                patch_size=(512, 512),
                trajectory="radial",
                normalize_kspace=True,
                kspace_percentile=0.95,
                normalize_images=True,
                normalization_type="standard",
                normalization_kwargs={},
                rescale_images=False,
                rescale_range=(-1.0, 1.0),
                rescale_percentiles=(0.0, 100.0),
                # Phase 11 renamed the top-level block; `from_training_config`
                # reads `config.undersampling`, so an `acceleration=` kwarg here
                # is simply never read and the schema default wins silently.
                undersampling=AccelConfig(),
                augmentation=None,
                transforms=[],
                coil_processing_mode="none",
            )
        )
        assert config.patch_size == (512, 512)
        assert config.trajectory_type == "radial"
        assert config.normalize_kspace is True
        assert config.kspace_percentile == 0.95
        assert config.acceleration == 4.0
        assert config.center_fraction == 0.1

    def test_an_omitted_patch_size_takes_the_schema_default(self):
        """Renamed from ``test_from_training_config_defaults_to_none_patch_size``.

        That test set ``patch_size=None`` and asserted the builder substituted
        ``(320, 320)``. Both halves are now obsolete: ``patch_size`` is a
        non-optional field on ``data.sampling`` with its own default, so a config
        cannot carry ``None``, and the builder no longer restates the fallback --
        it reads the declared field, which is the whole point of the schema
        owning it. Asserts the surviving behaviour: omit it, get the schema's
        value (normalised to 3-D by ``validate_patch_size``).
        """
        from spectramr.config.schemas.data import DataSamplingConfigSchema

        config = chain_config_from_training_config(DataConfigStub(acceleration=None))
        assert config.patch_size == DataSamplingConfigSchema().patch_size == (320, 320, 1)

    def test_graph_encoding_config(self):
        """Test graph encoding configuration."""
        graph_config = {"k_neighbors": 16, "max_nodes": 8192}
        config = TransformChainConfig(enable_graph_encoding=True, graph_config=graph_config)
        assert config.enable_graph_encoding is True
        assert config.graph_config == graph_config


class TestBuildTransformChain:
    """Tests for build_transform_chain."""

    def test_build_train_transforms_returns_compose(self):
        """The train chain is a tio.Compose."""
        config = TransformChainConfig()
        transforms = build_transform_chain(config, "train")
        assert isinstance(transforms, tio.Compose)

    def test_build_val_transforms_returns_compose(self):
        """The val chain is a tio.Compose."""
        config = TransformChainConfig()
        transforms = build_transform_chain(config, "val")
        assert isinstance(transforms, tio.Compose)


    def test_members_of_a_one_of_stop_copying_too(self):
        """OneOf keeps its members in transforms_dict, so a `.transforms` walk missed them."""
        from spectramr.data.chain.chain_compose import _compose_copying_once

        flip, noise = tio.RandomFlip(), tio.RandomNoise()
        _compose_copying_once([tio.OneOf({flip: 0.5, noise: 0.5}), tio.Compose([tio.RandomBlur()])])
        assert flip.copy is False and noise.copy is False

    def test_build_train_transforms_count_minimal(self):
        """Test that minimal config produces expected number of transforms."""
        config = TransformChainConfig(
            augmentation_config=None,
            normalize_kspace=False,
            normalize_images=False,
            enable_graph_encoding=False,
        )
        transforms = build_transform_chain(config, "train")
        # Should have: spatial consistency (first) + physics + spatial consistency (last)
        # = 3 transforms minimum
        assert len(transforms.transforms) >= 3

    def test_geometric_standardization_is_gone(self):
        """M1: the geometry branch is deleted, and this test replaces the one
        that proved it added transforms.

        That test constructed `TransformChainConfig(
        enable_geometric_standardization=True)` DIRECTLY — a state production
        could never reach, because `from_training_config` populated the flag
        with `getattr(_data_cfg, "enable_geometric_standardization", False)` on
        a name that is not a schema field. So it was green over a branch no arm
        had ever executed, while 11 arms declared the flag true in YAML and had
        the key dropped by the `extra="ignore"` block.

        It was DELETED rather than wired because the branch also appended
        `PhysicsSynchronization()`, which resolves its source key as "input"
        first — and on a k-space arm `input` IS k-space, so enabling it would
        have applied a second forward FFT on exactly those arms (A4).
        """
        import inspect

        assert not hasattr(TransformChainConfig(), "enable_geometric_standardization")
        # CODE only: the deletion note left in place necessarily names the
        # class it removed, so a raw substring check reads its own explanation
        # as a survival. (It did, on the first run of this test.)
        src = "".join(inspect.getsource(m) for m in (chain_plan, chain_layout_steps))
        code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("#"))
        assert "SmartGeometricStandardization" not in code

    def test_build_train_transforms_with_normalization(self):
        """Test that normalization options add transforms."""
        config_no_norm = TransformChainConfig(normalize_kspace=False, normalize_images=False)
        transforms_no_norm = build_transform_chain(config_no_norm, "train")

        config_with_kspace_norm = TransformChainConfig(normalize_kspace=True)
        transforms_with_kspace_norm = build_transform_chain(
            config_with_kspace_norm, "train"
        )

        # With kspace normalization should have more transforms
        assert len(transforms_with_kspace_norm.transforms) > len(transforms_no_norm.transforms)

    def test_build_val_transforms_excludes_augmentation(self):
        """Test that validation transforms do not include augmentation."""
        config = TransformChainConfig(augmentation_config=None)
        train_transforms = build_transform_chain(config, "train")
        val_transforms = build_transform_chain(config, "val")

        # Both should work but not error on missing augmentation
        assert isinstance(train_transforms, tio.Compose)
        assert isinstance(val_transforms, tio.Compose)

    def test_physics_transform_cartesian(self):
        """Test physics transform for Cartesian trajectory."""
        config = TransformChainConfig(trajectory_type="cartesian")
        transform = physics_stage._build_physics_transform(config)
        assert isinstance(transform, tio.Transform)

    def test_physics_transform_non_cartesian(self):
        """Test physics transform for non-Cartesian trajectories."""
        for traj in ["radial", "spiral", "golden_angle", "epi"]:
            config = TransformChainConfig(trajectory_type=traj)
            try:
                transform = physics_stage._build_physics_transform(config)
                assert isinstance(transform, tio.Transform)
            except ImportError as e:
                if "torchkbnufft" in str(e):
                    pytest.skip(f"Skipping {traj} test: torchkbnufft not installed")
                raise

    def test_physics_transform_none_defaults_to_cartesian(self):
        """Test that None trajectory defaults to Cartesian."""
        config = TransformChainConfig(trajectory_type=None)
        transform = physics_stage._build_physics_transform(config)
        assert isinstance(transform, tio.Transform)

    def test_spatial_consistency_transform(self):
        """Test that spatial consistency transform is created."""
        transform = chain_steps._build_spatial_consistency_transform()
        assert isinstance(transform, tio.Transform)

    def test_transform_pipeline_order_train(self):
        """Test that training transforms maintain correct order.

        Order should be:
        1. Spatial consistency (first)
        2. Geometry (if enabled)
        3. Physics sync after geometry
        4. Augmentations (if enabled)
        5. Physics sync after augmentation
        6. Physics dispatch
        7. Normalization
        8. Spatial consistency (last)
        """
        config = TransformChainConfig(
            augmentation_config=None,
            normalize_kspace=False,
            normalize_images=False,
        )
        transforms = build_transform_chain(config, "train")

        # Should have at least: spatial consistency (first) + geometry + physics sync +
        # physics dispatch + spatial consistency (last)
        assert len(transforms.transforms) >= 5

        # First should be EnsureSpatialConsistency
        from spectramr.data.plane.project.geometric import EnsureSpatialConsistency

        first_transform = transforms.transforms[0]
        assert isinstance(first_transform, EnsureSpatialConsistency)

        # The chain TERMINATES in _SyncSubjectAttributes (#1213) — a bookkeeping
        # no-op that mutates no tensor and adds no key, it only re-binds
        # ``Subject.__dict__`` so the patch sampler crops what the chain produced.
        # EnsureSpatialConsistency is still last among the transforms that touch
        # data, which is what this ordering contract is about.
        assert type(transforms.transforms[-1]).__name__ == "_SyncSubjectAttributes"
        last_transform = transforms.transforms[-2]
        assert isinstance(last_transform, EnsureSpatialConsistency)

    def test_transform_pipeline_order_val(self):
        """Test that validation transforms maintain correct order."""
        config = TransformChainConfig(
            augmentation_config=None,
            normalize_kspace=False,
            normalize_images=False,
        )
        transforms = build_transform_chain(config, "val")

        # First and last should be spatial consistency
        from spectramr.data.plane.project.geometric import EnsureSpatialConsistency

        first_transform = transforms.transforms[0]
        assert isinstance(first_transform, EnsureSpatialConsistency)

        # Terminal member is the __dict__ re-bind (#1213); see the train sibling.
        assert type(transforms.transforms[-1]).__name__ == "_SyncSubjectAttributes"
        last_transform = transforms.transforms[-2]
        assert isinstance(last_transform, EnsureSpatialConsistency)

    def test_multiple_trajectory_types(self):
        """Test building transforms for multiple trajectory types."""
        trajectories = ["cartesian", "radial", "spiral"]
        for traj in trajectories:
            config = TransformChainConfig(trajectory_type=traj)
            try:
                train_transforms = build_transform_chain(config, "train")
                val_transforms = build_transform_chain(config, "val")

                assert isinstance(train_transforms, tio.Compose)
                assert isinstance(val_transforms, tio.Compose)
            except ImportError as e:
                if "torchkbnufft" in str(e):
                    pytest.skip(f"Skipping {traj} test: torchkbnufft not installed")
                raise

    def test_config_immutability_after_factory_method(self):
        """Test that config from factory method is valid and frozen."""

        config = chain_config_from_training_config(
            DataConfigStub(
                patch_size=(256, 256),
                trajectory="radial",
                normalize_kspace=True,
                kspace_percentile=0.99,
                normalization_type="none",
                normalization_kwargs={},
                normalize_images=False,
                rescale_images=False,
                coil_processing_mode="none",
                rescale_range=(-1.0, 1.0),
                rescale_percentiles=(0.0, 100.0),
                acceleration=None,
            )
        )

        # Should not raise when building transforms
        try:
            train_transforms = build_transform_chain(config, "train")
            assert isinstance(train_transforms, tio.Compose)
        except ImportError as e:
            if "torchkbnufft" in str(e):
                pytest.skip("Skipping radial test: torchkbnufft not installed")
            raise


class TestTransformBuilderIntegration:
    """Integration tests for transform builder."""

    def test_complete_training_pipeline(self):
        """Test building a complete training pipeline."""
        config = TransformChainConfig(
            patch_size=(256, 256),
            standardization_mode="smart",
            trajectory_type="cartesian",
            normalize_kspace=False,
            normalize_images=False,
        )

        transforms = build_transform_chain(config, "train")
        assert isinstance(transforms, tio.Compose)
        assert len(transforms.transforms) > 0

    def test_complete_validation_pipeline(self):
        """Test building a complete validation pipeline."""
        config = TransformChainConfig(
            patch_size=(256, 256),
            standardization_mode="strict",
            trajectory_type="radial",
            normalize_kspace=True,
            normalize_images=True,
        )

        try:
            transforms = build_transform_chain(config, "val")
            assert isinstance(transforms, tio.Compose)
            assert len(transforms.transforms) > 0
        except ImportError as e:
            if "torchkbnufft" in str(e):
                pytest.skip("Skipping radial test: torchkbnufft not installed")
            raise

    def test_from_config_to_transforms_pipeline(self):
        """Test full pipeline from config object to transforms."""

        config = chain_config_from_training_config(
            DataConfigStub(
                patch_size=(512, 512),
                trajectory="spiral",
                normalize_kspace=True,
                kspace_percentile=0.99,
                normalize_images=False,
                normalization_type="none",
                normalization_kwargs={},
                rescale_images=False,
                rescale_range=(-1.0, 1.0),
                rescale_percentiles=(0.0, 100.0),
                coil_processing_mode="none",
                augmentation=None,
                acceleration=None,
            )
        )
        try:
            train_transforms = build_transform_chain(config, "train")
            val_transforms = build_transform_chain(config, "val")

            assert isinstance(train_transforms, tio.Compose)
            assert isinstance(val_transforms, tio.Compose)
            assert len(train_transforms.transforms) > 0
            assert len(val_transforms.transforms) > 0
        except ImportError as e:
            if "torchkbnufft" in str(e):
                pytest.skip("Skipping spiral test: torchkbnufft not installed")
            raise


class TestImageUndersamplingBridge:
    """The image→k-space bridge (exp_c1): opt-in, appended last, zero default blast radius."""

    def test_appended_when_flag_set(self):
        cfg = TransformChainConfig(acceleration=4, center_fraction=0.08, image_undersampling=True, mask_direction="y")
        for build in ("train", "val"):
            names = [type(t).__name__ for t in build_transform_chain(cfg, build).transforms]
            assert "RetrospectiveImageUndersampling" in names
            # must be LAST — degrade the final magnitude image, after all spatial ops.
            # The chain then terminates in the _SyncSubjectAttributes bookkeeping
            # no-op (#1213), which touches no tensor, so the contract this test
            # guards ("nothing transforms the image after the undersampling") holds
            # at names[-2].
            assert names[-1] == "_SyncSubjectAttributes"
            assert names[-2] == "RetrospectiveImageUndersampling"

    def test_absent_by_default(self):
        cfg = TransformChainConfig(acceleration=4, center_fraction=0.08, mask_direction="y")
        names = [
            type(t).__name__ for t in build_transform_chain(cfg, "train").transforms
        ]
        assert "RetrospectiveImageUndersampling" not in names


class TestValTransformsPicklable:
    """Regression: the val transform Compose must survive pickling.

    Python 3.14 changed the default multiprocessing start method on non-Mac
    POSIX from ``fork`` to ``forkserver``, which pickles the worker's arguments
    (including the Dataset and its transform Compose). The debug-stats probe
    used to be a *local* class (``<locals>.DebugStats`` inside the old val builder),
    whose pickle qualname contains ``<locals>`` and is therefore unpicklable —
    so val DataLoader workers crashed with ``PicklingError`` on the cluster.
    Hoisting it to module scope (``_ValDebugStats``) fixes it.
    """

    def test_val_compose_is_picklable(self):
        import pickle

        compose = build_transform_chain(TransformChainConfig(), "val")
        # Round-trips without PicklingError (the bug raised here).
        restored = pickle.loads(pickle.dumps(compose))
        assert isinstance(restored, tio.Compose)

    def test_debug_stats_is_module_level(self):
        compose = build_transform_chain(TransformChainConfig(), "val")
        debug = [t for t in compose.transforms if type(t).__name__ == "_ValDebugStats"]
        assert debug, "_ValDebugStats probe missing from val transforms"
        # A module-level class has no '<locals>' in its qualname (the tell of a
        # nested/local class that pickle cannot locate).
        assert "<locals>" not in type(debug[0]).__qualname__


# ── kspace_scale_domain reaches the transform (knob wiring, pitfall #15) ──────


class TestKSpaceScaleDomainWiring:
    """``data.kspace_scale_domain`` must reach KSpaceNormalizationTransform.

    A knob that parses but never reaches its consumer is the classic inert
    mechanism: the YAML would advertise a Parseval scale while the run silently
    used the k-space one.
    """

    @staticmethod
    def _cfg(**kw):
        from spectramr.data.chain.chain_config import TransformChainConfig

        base = dict(patch_size=(16, 16, 1), normalize_kspace=True, log_scaling=True)
        base.update(kw)
        return TransformChainConfig(**base)

    @staticmethod
    def _kspace_norm(pipeline):
        from spectramr.data.plane.project.normalization import KSpaceNormalizationTransform

        return [t for t in pipeline.transforms if isinstance(t, KSpaceNormalizationTransform)]


    @pytest.mark.parametrize("reference", ["target", "input"])
    @pytest.mark.parametrize("which", ["train", "val"])
    def test_scale_reference_forwarded_to_both_pipelines(self, reference, which):
        cfg = self._cfg(kspace_scale_reference=reference)
        found = self._kspace_norm(build_transform_chain(cfg, which))
        assert len(found) == 1
        assert found[0].spec.scale_reference == reference

    def test_from_training_config_reads_the_reference_knob(self):
        """Non-vacuous: the default is "target", so "input" proves the read."""
        from spectramr.config.schemas.data import DataConfigSchema
        from spectramr.data.chain.chain_config_reader import chain_config_from_training_config

        data = DataConfigSchema(
            processing={"enable_kspace_normalization": True, "kspace_scale_reference": "input"}
        )

        class _Proxy:
            def __init__(self, d):
                self._d = d
                self.undersampling = None

            def __getattr__(self, name):
                return getattr(self._d, name)

        resolved = chain_config_from_training_config(_Proxy(data))
        assert resolved.kspace_scale_reference == "input"

    def test_from_training_config_reads_the_data_knob(self):
        from spectramr.config.schemas.data import DataConfigSchema
        from spectramr.data.chain.chain_config_reader import chain_config_from_training_config

        # Canonical paths, resolved through `RENAMES`, not guessed:
        # `data.kspace_scale_domain` -> `data.processing.kspace_scale_domain`
        # is posture="raise" as of 2026-07-31, so the flat spelling this test
        # used no longer constructs at all. Its sibling
        # `data.normalize_kspace` -> `data.processing.enable_kspace_normalization`
        # is still posture="fold", but is written canonically here so the two
        # do not drift apart again.
        #
        # Non-vacuous: `kspace_scale_domain` defaults to "kspace", so asserting
        # "image" still proves the knob was read rather than defaulted.
        data = DataConfigSchema(
            processing={
                "enable_kspace_normalization": True,
                "kspace_scale_domain": "image",
            }
        )

        class _Proxy:
            def __init__(self, d):
                self._d = d
                # Mirrors the production ConfigProxy, which sets
                # `self.undersampling` (data_pipeline_director.py:341) precisely
                # so `__getattr__` does not delegate it to the data block.
                self.undersampling = None

            def __getattr__(self, name):
                return getattr(self._d, name)

        assert (
            chain_config_from_training_config(_Proxy(data)).kspace_scale_domain == "image"
        )


# ── B18: an unconstructible normalization_type must fail loud on BOTH paths ───


class TestUnknownNormalizationTypeRaises:
    """An image ``normalization_type`` the builder cannot construct must raise.

    Before this, the train path hit ``logger.warning`` and appended NO
    transform, and the val path had no unknown-type branch at all. Net effect:
    the arm trained AND was graded on un-normalised data, while only the train
    side even mentioned it -- a silent fallback (pitfall #9), which the sibling
    ``coil_processing_mode`` dispatch ~150 lines above has always rejected.
    Downstream it is worse than a no-op: a static ``data_range`` makes PSNR and
    SSIM meaningless once the images are off their assumed scale.
    """

    @staticmethod
    def _cfg(**kw):
        return TransformChainConfig(**{"patch_size": (16, 16, 1), **kw})

    def test_train_path_raises(self):
        with pytest.raises(ValueError, match="Unknown normalization_type"):
            build_transform_chain(self._cfg(normalization_type="scalar"), "train")

    def test_val_path_raises(self):
        """The path that previously had NO unknown-type branch at all.

        The train warning at least left a trace in the log; the val chain was
        silent, so the same unimplemented value also decided what every
        validation metric was computed on, with nothing to grep for.
        """
        with pytest.raises(ValueError, match="Unknown normalization_type"):
            build_transform_chain(self._cfg(normalization_type="scalar"), "val")

    @pytest.mark.parametrize("which", ["train", "val"])
    def test_message_names_the_offending_value_and_the_implemented_set(self, which):
        """Both paths share one message helper, so both stay actionable."""
        with pytest.raises(ValueError) as excinfo:
            build_transform_chain(self._cfg(normalization_type="scalar"), which)

        message = str(excinfo.value)
        assert "'scalar'" in message
        for valid in IMPLEMENTED_NORMALIZATION_TYPES:
            assert repr(valid) in message, f"{valid!r} missing from the error text"

    @pytest.mark.parametrize("which", ["train", "val"])
    def test_kspace_normalization_logs_the_skip_instead_of_raising(self, which, caplog):
        """``normalize_kspace=True`` deliberately skips image normalization.

        Image norms (ZNormalization / RescaleIntensity) assume magnitude images
        and clamp or shift values, which destroys complex k-space, so the whole
        image-normalization block -- the raise included -- sits behind the
        k-space gate inside ``resolve_image_normalization``. The value is
        therefore never dispatched and must not raise; the run says so in the
        log instead. The line is the resolver's, so it is patched there: the
        builder no longer has a copy of it to emit.
        """
        cfg = self._cfg(normalize_kspace=True, normalization_type="scalar")
        with caplog.at_level("INFO", logger="spectramr.data.normalization.image_spec"):
            pipeline = build_transform_chain(cfg, which)  # must NOT raise

        assert isinstance(pipeline, tio.Compose)
        assert "Image normalization 'scalar' SKIPPED" in caplog.text

    @pytest.mark.parametrize("which", ["train", "val"])
    @pytest.mark.parametrize("normalization_type", IMPLEMENTED_NORMALIZATION_TYPES)
    def test_every_implemented_type_builds(self, normalization_type, which):
        """Parametrised over the constant, not a hand-copied list.

        ``IMPLEMENTED_NORMALIZATION_TYPES`` is the SSOT the raise quotes, so a
        strategy added to it without both dispatch branches fails here rather
        than at queue-build time on the cluster. Covers ``'none'`` too: it is a
        member, so neither path may raise on it.
        """
        pipeline = build_transform_chain(self._cfg(normalization_type=normalization_type), which)
        assert isinstance(pipeline, tio.Compose)

    @pytest.mark.parametrize("which", ["train", "val"])
    def test_none_appends_no_intensity_transform(self, which):
        """``'none'`` means "no image normalization", not "quietly skipped".

        Re-pointed from ``_ComplexSafeIntensityTransform``, which no longer
        exists: ``normalization.py:1027`` records that
        :class:`ImageNormalizationTransform` *"replaced"* it, keeping the
        magnitude-first guarantee but narrowing it to the two strategies that
        need it (``ZSCORE``/``MINMAX``; ``PERCENTILE`` preserves phase by
        construction). The assertion is unchanged -- only its subject was
        renamed, so this was a stale test rather than the environment gap the
        ``ImportError`` on job 8004252 made it look like.
        """
        from spectramr.data.plane.project.normalization import ImageNormalizationTransform

        pipeline = build_transform_chain(self._cfg(normalization_type="none"), which)
        assert not [t for t in pipeline.transforms if isinstance(t, ImageNormalizationTransform)]


class TestNormalizationTypeSchemaBuilderBridge:
    """The schema Literal and the builder's implemented set must stay coherent.

    They are deliberately not identical: ``'robust_percentile'`` is accepted by
    the schema and folded to ``'percentile'`` by the alias table in
    ``NormalizationStrategy.from_string``, which ``resolve_image_normalization``
    reaches when a chain is built. That fold is the ONLY licensed gap --
    without it a schema-legal arm would reach the raise, which is how
    ``'scalar'`` (a Literal member with no dispatch branch on either path)
    survived unnoticed until it was removed.
    """

    def test_robust_percentile_is_kept_verbatim_and_folded_by_the_one_owner(self):
        """``from_training_config`` used to fold the spelling itself.

        That was a second copy of an alias the enum already owns (and the
        predict path carried a third). The config now carries the declared
        spelling untouched, and the chain built from it still normalizes with
        PERCENTILE -- the fold happened in the resolver, not in the builder.
        """
        from spectramr.data.normalization.strategy import NormalizationStrategy
        from spectramr.data.plane.project.normalization import ImageNormalizationTransform

        cfg = chain_config_from_training_config(
            DataConfigStub(normalization_type="robust_percentile")
        )
        assert cfg.normalization_type == "robust_percentile"
        assert cfg.normalization_type not in IMPLEMENTED_NORMALIZATION_TYPES

        for build in ("train", "val"):
            norms = [t for t in build_transform_chain(cfg, build).transforms if isinstance(t, ImageNormalizationTransform)]
            assert len(norms) == 1
            assert norms[0].spec.config.strategy is NormalizationStrategy.PERCENTILE

    def test_the_fold_is_the_only_gap_between_the_two_sets(self):
        from typing import get_args

        from spectramr.config.schemas.data import DataProcessingConfigSchema

        accepted = set(
            get_args(DataProcessingConfigSchema.model_fields["normalization_type"].annotation)
        )
        assert accepted - set(IMPLEMENTED_NORMALIZATION_TYPES) == {"robust_percentile"}, (
            "a schema-accepted normalization_type has no dispatch branch and no "
            "fold -- declaring it would now raise at transform-build time"
        )
        # Nothing may be implemented that the schema cannot express, either.
        assert set(IMPLEMENTED_NORMALIZATION_TYPES) <= accepted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestConfigDrivenTransformRegistry:
    """``data.processing.transforms`` resolves through the registry (D9).

    The old consumer matched the single literal ``"graph_encoding"`` and
    ``break``ed, so every other declared entry validated at load and was then
    silently discarded -- committed arms named for a transform trained without
    it and reported success.
    """

    def test_unregistered_name_raises(self):
        import pytest

        with pytest.raises(KeyError) as exc:
            chain_config_from_training_config(
                DataConfigStub(transforms=[{"name": "no_such_transform"}])
            )
        assert "no_such_transform" in str(exc.value)

    def test_dotted_path_raises_with_the_hint(self):
        """Four committed arms use this spelling; it never resolved."""
        import pytest

        with pytest.raises(KeyError) as exc:
            chain_config_from_training_config(
                DataConfigStub(
                    transforms=[
                        {"name": "spectramr.data.plane.project.slice_profile.SliceProfileTransform"}
                    ]
                )
            )
        assert "Dotted import paths" in str(exc.value)

    def test_entry_without_a_name_raises(self):
        """One committed arm spells the key ``type:`` instead of ``name:``."""
        import pytest

        with pytest.raises(ValueError, match="no 'name'"):
            chain_config_from_training_config(
                DataConfigStub(transforms=[{"type": "scout_acquisition"}])
            )

    def test_run_block_kwargs_are_injected_and_cannot_be_restated(self):
        """``mrf_spiral_trajectory_sim`` takes its schedule from ``mrf:``, the one owner."""
        from types import SimpleNamespace

        import pytest

        from spectramr.data.chain.chain_run_blocks import _DataWithRunBlocks

        def view(entry, mrf):
            return _DataWithRunBlocks(
                DataConfigStub(transforms=[entry]),
                undersampling=None,
                physics=None,
                mrf=mrf,
                run=SimpleNamespace(seed=3, seeds=RunSeedsSchema()),
            )

        mrf = SimpleNamespace(spiral_rotation_schedule="linear", n_timepoints=50)
        entry = {"name": "mrf_spiral_trajectory_sim", "kwargs": {"frames_per_input": 4}}
        cfg = chain_config_from_training_config(view(entry, mrf))
        injected = {"schedule": "linear", "n_timepoints": 50, "seed": 3, "nufft_backend": "native"}
        assert cfg.extra_transforms == [
            ("mrf_spiral_trajectory_sim", {"frames_per_input": 4, **injected})
        ]
        restated = {"name": "mrf_spiral_trajectory_sim", "kwargs": {"schedule": "golden_angle"}}
        with pytest.raises(ValueError, match="one owner"):
            chain_config_from_training_config(view(restated, mrf))
        with pytest.raises(ValueError, match=r"mrf\.spiral_rotation_schedule"):
            chain_config_from_training_config(view(entry, None))

    def test_registered_name_lands_in_extra_transforms(self):
        cfg = chain_config_from_training_config(
            DataConfigStub(transforms=[{"name": "phase_residual", "kwargs": {"kernel_size": 7}}])
        )
        assert cfg.extra_transforms == [("phase_residual", {"kernel_size": 7})]

    def test_flat_kwargs_are_accepted(self):
        """The committed ``graph_encoding`` arms write kwargs flat."""
        cfg = chain_config_from_training_config(
            DataConfigStub(
                transforms=[{"name": "graph_encoding", "k_neighbors": 12, "max_nodes": 512}]
            )
        )
        assert cfg.enable_graph_encoding is True
        assert cfg.graph_config == {"k_neighbors": 12, "max_nodes": 512, "run_seed": None}

    def test_graph_encoding_no_longer_short_circuits_the_rest(self):
        """The old loop ``break``ed on graph_encoding, dropping later entries."""
        cfg = chain_config_from_training_config(
            DataConfigStub(
                transforms=[
                    {"name": "graph_encoding"},
                    {"name": "phase_residual"},
                ]
            )
        )
        assert cfg.enable_graph_encoding is True
        assert [n for n, _ in cfg.extra_transforms] == ["phase_residual"]

    def test_transforms_are_appended_to_BOTH_chains(self):
        """Train-only application would grade the model on untransformed data."""
        cfg = TransformChainConfig(extra_transforms=[("phase_residual", {"kernel_size": 5})])
        for chain in ("TRAIN", "VAL"):
            out = []
            chain_steps._append_registry_transforms(
                out, cfg, chain, _DECLARED, frozenset()
            )
            assert len(out) == 1
            assert type(out[0]).__name__ == "PhaseResidualTransform"

    @staticmethod
    def _espirit(chain: str, **kwargs):
        cfg = TransformChainConfig(extra_transforms=[("espirit_sensitivity", kwargs)])
        out = []
        chain_steps._append_registry_transforms(out, cfg, chain, _DECLARED, frozenset())
        (transform,) = out
        return transform

    def test_the_espirit_map_cache_is_off_on_the_train_chain(self):
        """Queue workers are re-forked each epoch, so a train-chain cache only holds memory."""
        transform = self._espirit("TRAIN", acs_size=20)
        assert transform.cache_max_mb == 0
        assert transform.applied_record()["loader_chain"] == "TRAIN"
        assert transform.applied_record()["map_cache_mb"] == "0"

    def test_the_espirit_map_cache_is_on_on_the_val_chain(self):
        assert self._espirit("VAL", acs_size=20).cache_max_mb == 256
        assert self._espirit("VAL", acs_size=20, cache_max_mb=64).cache_max_mb == 64

    def test_an_explicit_train_chain_cache_raises(self):
        with pytest.raises(ValueError, match="cannot hit on the train chain"):
            self._espirit("TRAIN", acs_size=20, cache_max_mb=64)
        assert self._espirit("TRAIN", acs_size=20, cache_max_mb=0).cache_max_mb == 0

    def test_the_chain_is_not_a_yaml_kwarg(self):
        with pytest.raises(ValueError, match="from the chain builder"):
            self._espirit("VAL", loader_chain="TRAIN")

    def test_no_declarations_appends_nothing(self):
        out = []
        chain_steps._append_registry_transforms(
            out, TransformChainConfig(), "TRAIN", _DECLARED, frozenset()
        )
        assert out == []

    def test_the_guard_reads_the_field_directly_not_through_a_default(self):
        """A defaulted read here could never fire, and would hide a rename.

        The guard used ``getattr(config, "extra_transforms", None)``. The field
        is declared ``default_factory=list``, so it is present on every
        instance and the default was unreachable -- but an unreachable default
        is indistinguishable from one silently swallowing a renamed field, and
        that spelling would disable every declared transform on every arm
        without raising. ``check_getattr_names_a_real_field`` rejects the shape
        for exactly that reason.

        Asserted behaviourally: a receiver missing the field must RAISE, which
        is the property the defaulted read destroyed.
        """
        import dataclasses

        field_names = {f.name for f in dataclasses.fields(TransformChainConfig)}
        assert "extra_transforms" in field_names, "precondition"
        assert TransformChainConfig().extra_transforms == []

        class _ConfigWithoutTheField:
            pass

        with pytest.raises(AttributeError, match="extra_transforms"):
            chain_steps._append_registry_transforms(
                [], _ConfigWithoutTheField(), "TRAIN", _DECLARED, frozenset()
            )


class TestPhysicsSyncNamesItsSource:
    """The builder knows the arm is image-primary, so it names ``input`` as the source.

    The transform used to search ``mri -> image -> hr -> input -> target`` and needed
    an ``input_is_image`` flag to get past its own ambiguity guard (cluster job
    8012333). With the key named explicitly there is nothing left to infer.
    Asserted behaviourally: build the chain, look at the instance.
    """

    @staticmethod
    def _physics_sync_in(dataset_type, build="train"):
        from spectramr.config.schemas.augmentation import AugmentationConfigSchema
        from spectramr.data.plane.project.physics_sync import PhysicsSynchronization

        config = TransformChainConfig(
            augmentation_config=AugmentationConfigSchema(enabled=True, enable_flip=True),
            dataset_type=dataset_type,
        )
        built = build_transform_chain(config, build)
        return [t for t in built.transforms if isinstance(t, PhysicsSynchronization)]

    @pytest.mark.parametrize("build", ["train", "val"])
    def test_image_primary_arm_syncs_from_input(self, build):
        found = self._physics_sync_in("nifti_paired", build)
        assert len(found) == 1, "image-primary arm lost its PhysicsSynchronization"
        assert found[0].source_key == "input"

    @pytest.mark.parametrize("build", ["train", "val"])
    def test_kspace_arm_is_still_skipped_entirely(self, build):
        """A k-space arm's ``input`` IS k-space; syncing would FFT it twice (A4)."""
        assert self._physics_sync_in("m4raw", build) == []


class TestChainOutputSurvivesPatchExtraction:
    """The built chain's output must be what the patch sampler crops (#1213).

    ``tio.Subject`` mirrors its entries into ``self.__dict__``;
    ``Subject.__setitem__`` is not defined, so ``subject[key] = value`` diverges
    the two views silently. ``tio.Crop.apply_transform`` — the engine behind every
    :class:`torchio.data.PatchSampler` and therefore every ``tio.Queue`` — builds
    its output *solely* from ``__dict__``. A chain could run in full, mutate
    exactly what it was told to, and have the whole effect discarded at patch
    extraction: replaced images came back **pre-transform**, and newly-added
    non-image keys were **dropped**.

    Measured on the ``experiment_11_attention_none`` arm before the fix: the
    declared k-space normalization yielded ``|k|max 3.98`` on the Subject while
    the batch out of ``tio.Queue`` carried ``1974`` and neither ``kspace_scale``
    nor ``kspace_normalized`` — so the strategy's gate read "never normalized"
    and compensated, masking the loss (#1211).

    Both chains terminate in ``_SyncSubjectAttributes`` as the backstop.
    """

    @staticmethod
    def _kspace_subject() -> tio.Subject:
        """A DC-heavy k-space Subject shaped like the M4Raw loader's output."""
        import torch

        torch.manual_seed(0)
        k = torch.randn(2, 32, 32, 4) * 0.1
        k[:, 16, 16, :] = 2500.0
        return tio.Subject(input=tio.ScalarImage(tensor=k))

    @pytest.mark.parametrize(
        "build", ["train", "val"]
    )
    def test_both_chains_terminate_in_the_attribute_sync(self, build) -> None:
        """The backstop is present and last, on both splits.

        Last matters: a sync placed mid-chain leaves every later member free to
        desync again.
        """
        names = [type(t).__name__ for t in build_transform_chain(TransformChainConfig(), build).transforms]
        assert names[-1] == "_SyncSubjectAttributes"
        assert names.count("_SyncSubjectAttributes") == 1

    @pytest.mark.parametrize(
        "build", ["train", "val"]
    )
    def test_a_patch_of_the_chain_output_is_normalized(self, build) -> None:
        """The declared normalization reaches the patch, markers and all.

        The end-to-end assertion the defect defeated: build the real chain with
        ``normalize_kspace`` declared, run it, then extract a patch the way
        ``tio.Queue`` does. A ``log1p``-compressed float32 magnitude cannot exceed
        ~44, so a patch near the input's 2500 means the chain's work was thrown
        away.
        """
        config = TransformChainConfig(
            normalize_kspace=True,
            kspace_percentile=0.95,
            log_scaling=True,
            patch_size=(16, 16, 1),
        )
        chain = build_transform_chain(config, build)
        normalized = chain(self._kspace_subject())
        assert float(normalized["input"].data.abs().max()) < 44.0  # sanity: it ran

        sampler = tio.UniformSampler((16, 16, 1))
        patch = next(iter(sampler(normalized)))

        assert float(patch["input"].data.abs().max()) < 44.0
        for key in ("kspace_scale", "kspace_log_scaled", "kspace_normalized"):
            assert key in patch, f"{key!r} dropped at patch extraction (#1213)"
        assert bool(patch["kspace_normalized"]) is True

    @pytest.mark.parametrize(
        "build", ["train", "val"]
    )
    def test_attribute_access_agrees_with_item_access(self, build) -> None:
        """``subject.input`` must return what ``subject['input']`` returns.

        The sampler-independent half of #1213, and the val chain's *live* reason to
        carry the sync. ``tio.Subject`` mirrors its entries into ``__dict__``
        precisely so attribute access works, so an unsynced chain hands
        ``subject.input`` the **pre-transform** object with no crop anywhere in the
        pipeline. Val never patch-samples (``data.modes.val`` accepts only
        ``full``), so without this consumer the val-side sync would read as dead weight and be
        removed by the next person to tidy the chain.
        """
        config = TransformChainConfig(
            normalize_kspace=True,
            kspace_percentile=0.95,
            log_scaling=True,
        )
        out = build_transform_chain(config, build)(self._kspace_subject())

        assert out.input is out["input"], "attribute access reads a stale __dict__"
        assert float(out.input.data.abs().max()) < 44.0


class TestBaseAccelerationIsAppliedLiterally:
    """Cohort review 2026-09-02 (T0.3): the loader used to substitute ``max_acceleration``
    whenever ``base_acceleration <= 1.0``, so "1.0 = fully sampled" became 8x."""

    @staticmethod
    def _config(base: float, maximum: float = 8.0):
        class AccelConfig:
            base_acceleration = base
            max_acceleration = maximum
            center_fraction = 0.08

        return chain_config_from_training_config(
            DataConfigStub(patch_size=(64, 64), trajectory="cartesian", undersampling=AccelConfig())
        )

    def test_base_one_means_fully_sampled_not_the_maximum(self):
        """The planted violation: base 1.0 with max 8.0 used to give 8.0."""
        assert self._config(1.0, 8.0).acceleration == 1.0

    def test_base_above_one_is_applied_as_declared(self):
        assert self._config(4.0, 32.0).acceleration == 4.0


class TestBothChainsResolveThroughTheOneOwner:
    """Neither chain decides image normalization itself any more.

    The three decisions -- k-space precedence, the ``robust_percentile`` fold
    and the spec -- used to be copied into the train chain, the val chain and
    ``pipelines/infer.py``. A copy that drifts does not raise; it produces a
    differently scaled tensor on one side. So the guard is not "the outputs
    agree today" but "there is exactly one call, and the transform appended is
    the object that call returned".
    """

    @pytest.mark.parametrize("which", ["train", "val"])
    def test_the_chain_makes_exactly_one_call_and_appends_its_answer(self, which, monkeypatch):
        from spectramr.data.normalization import image_spec as norm_mod
        from spectramr.data.plane.project.normalization import ImageNormalizationTransform

        calls: list[tuple[dict, object]] = []
        real = norm_mod.resolve_image_normalization

        def _recording(**kwargs):
            spec = real(**kwargs)
            calls.append((kwargs, spec))
            return spec

        monkeypatch.setattr(norm_mod, "resolve_image_normalization", _recording)
        cfg = TransformChainConfig(
            patch_size=(16, 16, 1),
            normalization_type="robust_percentile",
            dataset_type="nifti",
        )
        pipeline = build_transform_chain(cfg, which)

        assert len(calls) == 1, "one owner means one call per chain"
        kwargs, spec = calls[0]
        assert kwargs == {
            "normalization_type": "robust_percentile",
            "dataset_type": "nifti",
            "normalization_kwargs": {},
            "kspace_normalization_enabled": False,
            "coil_processing_mode": "none",
            "declared_output": "image",
        }, "the chain hands the resolver the declared spelling, unfolded"
        appended = [t for t in pipeline.transforms if isinstance(t, ImageNormalizationTransform)]
        assert len(appended) == 1
        assert appended[0].spec is spec, (
            "the transform must carry the resolver's spec, not a re-derivation"
        )

    @pytest.mark.parametrize("which", ["train", "val"])
    def test_a_none_answer_appends_nothing(self, which, monkeypatch):
        """The k-space precedence verdict is the resolver's; the chain obeys it."""
        from spectramr.data.normalization import image_spec as norm_mod
        from spectramr.data.plane.project.normalization import ImageNormalizationTransform

        monkeypatch.setattr(norm_mod, "resolve_image_normalization", lambda **kw: None)
        cfg = TransformChainConfig(patch_size=(16, 16, 1), normalization_type="percentile")
        pipeline = build_transform_chain(cfg, which)
        assert not [t for t in pipeline.transforms if isinstance(t, ImageNormalizationTransform)]

    def test_the_builder_no_longer_spells_the_fold(self):
        """Source guard for the copy that was deleted, with its shape pinned.

        The fold copy read ``if normalization_type == "robust_percentile"``.
        A re-introduced copy in any spelling of that comparison turns this red.
        """
        import inspect

        from spectramr.data.chain import chain_coil_steps, chain_config, chain_config_reader, chain_layout_steps, chain_plan, chain_run_blocks, chain_steps

        modules = (
            chain_config,
            chain_config_reader,
            chain_run_blocks,
            chain_steps,
            chain_coil_steps,
            chain_layout_steps,
            chain_plan,
        )
        assert not _fold_copies("".join(inspect.getsource(m) for m in modules)), (
            "the builder folds robust_percentile itself again; the alias table "
            "in NormalizationStrategy.from_string is the one owner"
        )

    def test_the_source_guard_sees_a_planted_copy(self):
        """A guard is only a guard for the shape it has been watched to catch."""
        planted = 'x = 1\nif normalization_type == "robust_percentile":\n    normalization_type = "percentile"\n'
        assert _fold_copies(planted) == [2]
        planted_single = "if nt == 'robust_percentile': nt = 'percentile'"
        assert _fold_copies(planted_single) == [1]
        assert _fold_copies("# the fold lives in from_string\n") == []


def _fold_copies(source: str) -> list[int]:
    """Line numbers of ``== "robust_percentile"`` comparisons in code (not comments)."""
    import re

    pattern = re.compile(r"""==\s*['"]robust_percentile['"]""")
    hits = []
    for lineno, line in enumerate(source.splitlines(), start=1):
        code = line.split("#", 1)[0]
        if pattern.search(code):
            hits.append(lineno)
    return hits


# ── #2093: the coil mode the three prior-method arms need ─────────────────────


class TestCoilModeDispatchForPriorMethodArms:
    """``rss_per_channel`` mounts a combine; ``rss`` deliberately still does not.

    CDiffMR, FDB and Shen 2024 are all single-coil methods whose networks take
    two channels, so 4-coil M4Raw has to be reduced before the model sees it.
    ``rss`` cannot do that job: it has always declared "the source is already
    combined" and mounted nothing, and seven arms rely on that reading. The
    second test is what stops this change from quietly altering them.
    """

    @staticmethod
    def _cfg(mode: str):
        return TransformChainConfig(patch_size=(16, 16, 1), coil_processing_mode=mode)

    @staticmethod
    def _combine_transforms(pipeline):
        from spectramr.data.plane.project.kspace_coil_transforms import CoilCombineTransform

        return [t for t in pipeline.transforms if isinstance(t, CoilCombineTransform)]

    @pytest.mark.parametrize("which", ["train", "val"])
    def test_rss_per_channel_mounts_the_combine(self, which):
        mounted = self._combine_transforms(build_transform_chain(self._cfg("rss_per_channel"), which))

        assert len(mounted) == 1
        assert mounted[0].method == "rss_per_channel"

    @pytest.mark.parametrize("which", ["train", "val"])
    def test_rss_still_mounts_nothing(self, which):
        """The planted red. Giving ``rss`` a transform would change 7 arms in place."""
        assert self._combine_transforms(build_transform_chain(self._cfg("rss"), which)) == []

    def test_an_unknown_mode_still_raises(self):
        """Widening the dispatch must not widen it to everything (pitfall #9)."""
        with pytest.raises(ValueError, match="Unknown coil_processing_mode"):
            build_transform_chain(self._cfg("rss_per_coil"), "train")


def test_mask_direction_reaches_the_cartesian_masking_transform():
    """`undersampling.mask_direction` is read by the builder and lands on the transform."""
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    cfg = TransformChainConfig(
        trajectory_type="cartesian", acceleration=4, center_fraction=0.08, mask_direction="x"
    )
    transform = physics_stage._build_physics_transform(cfg)
    assert isinstance(transform, PhysicsInformedMasking) and transform.line_axis == "x"
    default = physics_stage._build_physics_transform(
        TransformChainConfig(trajectory_type="cartesian", acceleration=4, center_fraction=0.08, mask_direction="y")
    )
    assert default.line_axis == "y"


def test_the_injection_log_names_the_declared_factor_as_outer_line_only(caplog):
    """#2382: an ``acc=4x`` line read as R4 while the mask realised R 3.24."""
    cfg = TransformChainConfig(trajectory_type="cartesian", acceleration=4, center_fraction=0.08, mask_direction="y")
    with caplog.at_level("INFO", logger="spectramr.data.chain.physics_stage"):
        physics_stage._build_physics_transform(cfg)
    assert "declared acc=4x over the non-ACS lines" in caplog.text
    assert "realised" in caplog.text


def test_phase_encode_axis_is_read_from_the_data_block_not_the_design_block():
    """`data.acquisition` carries the axis; a TrainingSettings' top-level
    `acquisition:` is the acquisition-design block and must not be read (#2160)."""
    from types import SimpleNamespace

    from spectramr.data.chain.chain_run_blocks import _phase_encode_axis_of

    data = SimpleNamespace(acquisition=SimpleNamespace(phase_encode_axis=-1))
    assert _phase_encode_axis_of(data) == -1
    settings = SimpleNamespace(data=data, acquisition=SimpleNamespace(codesign=None))
    assert _phase_encode_axis_of(settings) == -1
    assert _phase_encode_axis_of(SimpleNamespace(acquisition=None)) is None
    cfg = TransformChainConfig(
        trajectory_type="cartesian",
        acceleration=4,
        center_fraction=0.08,
        mask_direction="phase",
        phase_encode_axis=-1,
    )
    assert physics_stage._build_physics_transform(cfg).line_axis == "x"


def test_at_base_one_the_loader_masks_nothing_and_reads_no_direction():
    """#1082: the audit calls a base-1 bin-wise arm's mask_direction unread on this branch."""
    from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

    cfg = TransformChainConfig(
        trajectory_type="cartesian", acceleration=1, center_fraction=0.08, mask_direction="x"
    )
    transform = physics_stage._build_physics_transform(cfg)
    assert not isinstance(transform, PhysicsInformedMasking)


class TestTheTwinIsReachableFromTheRunConfig:
    """``physics`` is a run-level block. The data builders used to hand the builder a
    data-only proxy, so ``physics.digital_twin.apply_as_transform`` was never read."""

    @staticmethod
    def _settings(apply: bool, **twin_extra):
        from types import SimpleNamespace

        from spectramr.config.schemas.acceleration import AccelerationConfigSchema
        from spectramr.config.schemas.physics import PhysicsConfigSchema
        from spectramr.config.schemas.seeds import RunSeedsSchema

        twin = {
            **twin_extra,
            "apply_as_transform": apply,
            "enable_b0": False,
            "enable_b1": False,
            "enable_motion": True,
            "motion_severity": 3.0,
        }
        data = DataConfigStub(patch_size=(32, 32, 1), coil_processing_mode="none")
        data.acquisition = SimpleNamespace(phase_encode_axis=-1)
        return SimpleNamespace(
            data=data,
            undersampling=AccelerationConfigSchema(base_acceleration=1.0),
            physics=PhysicsConfigSchema(field_strength=0.3, digital_twin=twin),
            run=SimpleNamespace(seed=0, seeds=RunSeedsSchema()),
        )

    @staticmethod
    def _twins(pipeline):
        from spectramr.data.plane.project.digital_twin_degradation import DigitalTwinDegradation

        return [t for t in pipeline.transforms if isinstance(t, DigitalTwinDegradation)]

    @pytest.mark.parametrize("which", ["train", "val"])
    def test_the_flag_puts_a_firing_twin_in_both_chains(self, which):
        import torch

        cfg = chain_config_from_settings(self._settings(True))
        assert cfg.digital_twin_field_strength_t == 0.3
        (twin,) = self._twins(build_transform_chain(cfg, which))
        torch.manual_seed(0)
        out = twin(
            tio.Subject(kspace=tio.ScalarImage(tensor=torch.randn(2, 32, 32, 1)), file_id="f0")
        )
        assert not torch.allclose(out["input"].data, out["target"].data, atol=1e-4)


    @pytest.mark.parametrize("which", ["train", "val"])
    def test_no_twin_when_the_flag_is_off(self, which):
        cfg = chain_config_from_settings(self._settings(False))
        assert self._twins(build_transform_chain(cfg, which)) == []

    def test_a_bare_data_config_builds_without_run_blocks(self):
        cfg = chain_config_from_settings(DataConfigStub(patch_size=(32, 32, 1)))
        assert cfg.digital_twin_apply is False


class TestSamplingPatternReachesTheLoaderMask:
    """``undersampling.sampling_pattern`` is read from the run config into the Cartesian mask."""

    @staticmethod
    def _settings(base: float, pattern: str | None):
        from types import SimpleNamespace

        from spectramr.config.schemas.acceleration import AccelerationConfigSchema

        return SimpleNamespace(
            data=DataConfigStub(patch_size=(256, 256, 1), trajectory="cartesian"),
            undersampling=AccelerationConfigSchema(
                base_acceleration=base,
                center_fraction=0.08,
                mask_direction="phase",
                sampling_pattern=pattern,
            ),
        )


    def test_a_pattern_on_the_unmasked_route_raises(self):
        with pytest.raises(ValueError, match="sampling_pattern"):
            chain_config_from_settings(self._settings(1.0, "variable_density_1d"))

    def test_a_pattern_the_loader_cannot_draw_raises(self):
        cfg = TransformChainConfig(
            trajectory_type="cartesian", acceleration=8, center_fraction=0.08, sampling_pattern="radial", mask_direction="y"
        )
        with pytest.raises(ValueError, match="cannot draw"):
            physics_stage._build_physics_transform(cfg)

    def test_a_pattern_on_a_non_cartesian_route_raises(self):
        cfg = TransformChainConfig(
            trajectory_type="radial", acceleration=8, sampling_pattern="variable_density_1d"
        )
        with pytest.raises(ValueError, match="Cartesian loader mask"):
            physics_stage._build_physics_transform(cfg)


_SHEAF_MC_ARM = "experiments/inprogress/novel_2026/breakthrough_sheaf_multi_contrast.yaml"


def test_joint_stacked_combine_keeps_one_coil_group():
    assert chain_config_from_training_config(DataConfigStub()).coil_channel_groups == 1


@pytest.mark.parametrize("which", ["train", "val"])
def test_per_contrast_combine_reaches_the_pipeline_from_the_arm(which):
    """Reachability: the sheaf multi-contrast arm's YAML -> loaded settings -> the built
    pipeline serves one channel per stacked contrast, each combined from its own coils."""
    import numpy as np
    import torch

    from spectramr.config.settings import TrainingSettings

    cfg = chain_config_from_settings(TrainingSettings.from_yaml(_SHEAF_MC_ARM))
    assert cfg.coil_channel_groups == 2
    # Real-interleaved coils, 2 source then 2 target, as the M4Raw stacked route serves them;
    # the target contrast is zero so its channel must come out zero.
    k = torch.randn(8, 32, 32, 1, generator=torch.Generator().manual_seed(0))
    k[4:] = 0.0
    subject = tio.Subject(
        **{
            key: tio.ScalarImage(tensor=k.clone(), affine=np.eye(4))
            for key in ("input", "target", "kspace", "measured_kspace")
        }
    )
    out = build_transform_chain(cfg, which)(subject)
    for key in ("input", "target"):
        data = out[key].data
        assert data.shape[0] == 2, key
        assert data[0].abs().sum() > 0, key
        assert data[1].abs().sum() == 0, key


class TestSleKappaMaskIsReachableFromTheRunConfig:
    """`undersampling.sampling_pattern: sle_kappa` reaches the loader mask in both chains."""

    @staticmethod
    def _settings(**undersampling):
        from types import SimpleNamespace

        from spectramr.config.schemas.acceleration import AccelerationConfigSchema

        return SimpleNamespace(
            data=DataConfigStub(
                patch_size=(32, 32, 1), coil_processing_mode="none", trajectory="cartesian"
            ),
            undersampling=AccelerationConfigSchema(**{"mask_direction": "y", **undersampling}),
        )

    @staticmethod
    def _masking(pipeline):
        from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

        (masking,) = [t for t in pipeline.transforms if isinstance(t, PhysicsInformedMasking)]
        return masking


    @pytest.mark.parametrize(
        "undersampling, trajectory",
        [({"base_acceleration": 1.0}, "cartesian"), ({"base_acceleration": 4}, "radial")],
    )
    def test_an_sle_pattern_the_loader_never_builds_raises(self, undersampling, trajectory):
        cfg = TransformChainConfig(
            trajectory_type=trajectory,
            acceleration=undersampling["base_acceleration"],
            center_fraction=0.08,
            sampling_pattern="sle_kappa",
        )
        with pytest.raises(ValueError, match="sampling_pattern='sle_kappa'"):
            physics_stage._build_physics_transform(cfg)


class TestRunSeedInjection:
    """``run.seed`` reaches the per-sample-seeded transforms; the run block is its one owner."""

    @staticmethod
    def _view(transforms, seed=7):
        from types import SimpleNamespace

        from spectramr.config.schemas.data import DataProcessingConfigSchema
        from spectramr.config.schemas.seeds import RunSeedsSchema
        from spectramr.data.chain.chain_run_blocks import _DataWithRunBlocks

        cfg = DataConfigStub(processing=DataProcessingConfigSchema(transforms=transforms))
        run = None if seed is None else SimpleNamespace(seed=seed, seeds=RunSeedsSchema())
        return _DataWithRunBlocks(cfg, undersampling=None, physics=None, run=run)

    def test_run_seed_lands_in_registry_and_graph_kwargs(self):
        config = chain_config_from_training_config(
            self._view(
                [
                    {"name": "synthetic_marker", "kwargs": {"num_markers": 2}},
                    {"name": "graph_encoding", "kwargs": {"k_neighbors": 4, "max_nodes": 16}},
                ]
            )
        )
        assert dict(config.extra_transforms)["synthetic_marker"]["run_seed"] == 7
        assert config.graph_config["run_seed"] == 7
        val = build_transform_chain(config, "val")
        graph = [t for t in val.transforms if type(t).__name__ == "GraphEncodingTransform"]
        assert graph and graph[0].run_seed == 7

    def test_without_a_run_block_the_seed_is_none(self):
        config = chain_config_from_training_config(
            self._view([{"name": "synthetic_marker", "kwargs": {}}], seed=None)
        )
        assert dict(config.extra_transforms)["synthetic_marker"]["run_seed"] is None

    def test_a_transform_without_run_seed_is_left_alone(self):
        config = chain_config_from_training_config(
            self._view([{"name": "phase_residual", "kwargs": {}}])
        )
        assert "run_seed" not in dict(config.extra_transforms)["phase_residual"]

    def test_the_injected_seed_is_the_plans_data_sample_root(self, monkeypatch):
        from spectramr.core.seeding import SeedPlan

        monkeypatch.setattr(SeedPlan, "root_seed", lambda self, name: 1000 + len(name))
        config = chain_config_from_training_config(
            self._view([{"name": "synthetic_marker", "kwargs": {}}])
        )
        assert dict(config.extra_transforms)["synthetic_marker"]["run_seed"] == 1011

    def test_restating_run_seed_in_yaml_raises(self):
        with pytest.raises(ValueError, match=r"SeedPlan"):
            chain_config_from_training_config(
                self._view([{"name": "synthetic_marker", "kwargs": {"run_seed": 1}}])
            )


class TestValKSpaceNormalizationPrecedesMasking:
    """The val chain measures the k-space scale before the mask, as the train chain does."""

    @staticmethod
    def _config(**kw) -> TransformChainConfig:
        base = {
            "patch_size": (32, 48, 1),
            "coil_processing_mode": "rss_image",
            "trajectory_type": "cartesian",
            "acceleration": 4,
            "center_fraction": 0.08,
            "normalize_kspace": True,
            "mask_direction": "y",
        }
        base.update(kw)
        return TransformChainConfig(**base)

    @staticmethod
    def _segment(chain: tio.Compose) -> list[type]:
        from spectramr.data.plane.project.kspace_coil_transforms import CoilCombineTransform
        from spectramr.data.plane.project.normalization import KSpaceNormalizationTransform
        from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

        kinds = (KSpaceNormalizationTransform, PhysicsInformedMasking, CoilCombineTransform)
        return [type(t) for t in chain.transforms if isinstance(t, kinds)]

    def test_val_kspace_norm_precedes_masking(self):
        from spectramr.data.plane.project.normalization import KSpaceNormalizationTransform
        from spectramr.data.plane.project.tio_physics import PhysicsInformedMasking

        kinds = [type(t) for t in build_transform_chain(self._config(), "val")]
        assert kinds.index(KSpaceNormalizationTransform) < kinds.index(PhysicsInformedMasking)

    def test_train_and_val_order_the_kspace_segment_identically(self):
        config = self._config()
        train = self._segment(build_transform_chain(config, "train"))
        val = self._segment(build_transform_chain(config, "val"))
        assert len(train) == 3
        assert train == val

    def test_val_scale_matches_train_with_input_reference(self):
        import torch

        def subject() -> tio.Subject:
            gen = torch.Generator().manual_seed(0)
            kspace = torch.randn(4, 32, 48, 1, dtype=torch.complex64, generator=gen)
            stacked = torch.stack([kspace.real, kspace.imag], dim=1).flatten(0, 1)
            return tio.Subject(
                kspace=tio.ScalarImage(tensor=stacked.clone()),
                input=tio.ScalarImage(tensor=stacked.clone()),
            )

        config = self._config(kspace_scale_reference="input")
        train = build_transform_chain(config, "train")(subject())
        val = build_transform_chain(config, "val")(subject())
        torch.testing.assert_close(
            torch.as_tensor(val["kspace_scale"]), torch.as_tensor(train["kspace_scale"])
        )


class TestUnknownCoilModeRaises:
    """The unknown-``coil_processing_mode`` message names the schema's modes.

    Both chains used to hand-write their own list, and the two lists disagreed
    with the schema (``compressed_sensing`` is rejected upstream and has no
    branch; the val copy omitted ``flatten`` and ``svd``). The message is now
    built from the schema Literal, so it cannot drift from what the config
    accepts.
    """

    @pytest.mark.parametrize("which", ["train", "val"])
    def test_message_lists_exactly_the_schema_modes(self, which):
        schema_modes = set(
            get_args(CoilsConfigSchema.model_fields["processing_mode"].annotation)
        )
        with pytest.raises(ValueError, match="Unknown coil_processing_mode") as excinfo:
            build_transform_chain(TransformChainConfig(patch_size=(16, 16, 1), coil_processing_mode="bogus"), which)

        quoted = set(re.findall(r"'([a-z_]+)'", str(excinfo.value)))
        assert quoted - {"bogus"} == schema_modes
        assert "compressed_sensing" not in str(excinfo.value)


class TestValDebugStatsCost:
    """The val probe logs at DEBUG and does no reductions when DEBUG is off."""

    def test_val_debug_stats_silent_at_info(self, caplog):
        import logging

        import torch

        from spectramr.data.plane.project.chain_bookkeeping import _ValDebugStats

        subject = tio.Subject(input=tio.ScalarImage(tensor=torch.rand(1, 4, 4, 1)))
        with caplog.at_level(logging.INFO, logger="spectramr.data.plane.project.chain_bookkeeping"):
            _ValDebugStats()(subject)
        assert not [r for r in caplog.records if "[VAL-DEBUG]" in r.getMessage()]

    def test_val_debug_stats_does_no_reduction_when_debug_off(self, monkeypatch):
        import logging
        from unittest import mock

        import torch

        from spectramr.data.plane.project.chain_bookkeeping import _ValDebugStats

        logger = logging.getLogger("spectramr.data.plane.project.chain_bookkeeping")
        monkeypatch.setattr(logger, "level", logging.INFO)
        subject = tio.Subject(input=tio.ScalarImage(tensor=torch.rand(1, 4, 4, 1)))
        with mock.patch.object(torch.Tensor, "min", side_effect=AssertionError("reduction ran")) as m:
            _ValDebugStats()(subject)
        m.assert_not_called()


class TestSyncFollowsTheServedInput:
    """The sync gate asks what the input is at its position, not what the dataset is.

    An ``rss_image`` M4Raw arm whose combine has already run serves a magnitude image,
    so its ``kspace`` is ``fft2c(input)``. A raw-coil or SVD arm, or a combine still
    pending, serves complex k-space and gets no sync (A4).
    """

    @staticmethod
    def _config(dataset_type: str, coil_mode: str, **kwargs) -> TransformChainConfig:
        from spectramr.config.schemas.augmentation import AugmentationConfigSchema

        return TransformChainConfig(
            patch_size=(16, 16, 1),
            augmentation_config=AugmentationConfigSchema(
                enabled=True, probability=0.0, enable_flip=True, prob_flip=0.0
            ),
            dataset_type=dataset_type,
            coil_processing_mode=coil_mode,
            **kwargs,
        )

    @staticmethod
    def _syncs(chain) -> list:
        from spectramr.data.plane.project.physics_sync import PhysicsSynchronization

        return [t for t in chain.transforms if isinstance(t, PhysicsSynchronization)]

    @pytest.mark.parametrize("build", ["train", "val"])
    def test_rss_image_arm_before_augmentation_syncs_the_magnitude(self, build) -> None:
        """Acceleration 1 keeps the combine before augmentation, so input is real magnitude."""
        import torch

        from spectramr.infrastructure.physics.fft_ops import fft2c

        config = self._config("m4raw", "rss_image", acceleration=1)
        torch.manual_seed(0)
        coils = torch.randn(4, 16, 16, 1, dtype=torch.complex64)
        subject = tio.Subject(
            input=tio.ScalarImage(tensor=coils.clone()),
            target=tio.ScalarImage(tensor=coils.clone()),
        )
        out = build_transform_chain(config, build)(subject)

        assert out["input"].data.shape[0] == 1 and not out["input"].data.is_complex()
        k = fft2c(out["input"].data.to(torch.complex64).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        expected = torch.view_as_real(k).permute(0, 4, 1, 2, 3).flatten(0, 1)
        torch.testing.assert_close(out["kspace"].data, expected)

    @pytest.mark.parametrize(
        ("dataset_type", "coil_mode", "kwargs"),
        [
            (
                "m4raw",
                "rss_image",
                {"acceleration": 4, "trajectory_type": "cartesian", "mask_direction": "y"},
            ),
            ("m4raw", "none", {"acceleration": 1}),
            ("m4raw", "svd", {"acceleration": 1}),
            ("fastmri_kspace", "none", {"acceleration": 1}),
        ],
        ids=["rss_image_deferred", "raw_coils", "svd", "fastmri_kspace"],
    )
    def test_complex_kspace_input_gets_no_sync(self, dataset_type, coil_mode, kwargs) -> None:
        """Deferred rss, raw coils, SVD and fastMRI all serve complex k-space at the sync."""
        config = self._config(dataset_type, coil_mode, **kwargs)
        assert self._syncs(build_transform_chain(config, "train")) == []
        assert self._syncs(build_transform_chain(config, "val")) == []


def test_minimum_size_padding_keeps_the_support_a_binary_label_map_padded_with_zeros() -> None:
    """A re-wrap as ScalarImage would expose the 0/1 support mask to intensity transforms."""
    import torch

    from spectramr.data.acquired_support import ACQUIRED_SUPPORT_KEY
    from spectramr.data.plane.project.minimum_spatial_size import _EnsureMinimumSpatialSize

    support = torch.zeros(1, 6, 8, 2, dtype=torch.uint8)
    support[..., 2:5, :] = 1
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=torch.randn(2, 6, 8, 2)),
        **{ACQUIRED_SUPPORT_KEY: tio.LabelMap(tensor=support)},
    )
    out = _EnsureMinimumSpatialSize((10, 8, 1))(subject)

    field = out[ACQUIRED_SUPPORT_KEY]
    assert isinstance(field, tio.LabelMap) and isinstance(out["input"], tio.ScalarImage)
    assert field.data.shape == (1, 10, 8, 2) and field.data.dtype == torch.uint8
    assert set(field.data.unique().tolist()) <= {0, 1}
    assert not bool(field.data[:, :2].any()) and not bool(field.data[:, -2:].any())
    assert torch.equal(field.data[:, 2:8], support)


class TestAcquiredExtentStamp:
    """A twin arm's chains stamp the acquired extent before any crop or pad."""

    @staticmethod
    def _names(compose) -> list[str]:
        return [type(t).__name__ for t in compose.transforms]

    def test_both_chains_stamp_before_the_size_step_when_the_twin_is_on(self):
        config = TransformChainConfig(stamp_acquired_extent=True)
        for build in ("train", "val"):
            names = self._names(build_transform_chain(config, build))
            assert names.index("StampAcquiredExtent") < names.index("_EnsureMinimumSpatialSize")

    def test_no_stamp_without_a_twin(self):
        names = self._names(build_transform_chain(TransformChainConfig(), "train"))
        assert "StampAcquiredExtent" not in names

    def test_crop_or_pad_is_refused_for_a_twin_arm(self):
        config = TransformChainConfig(
            stamp_acquired_extent=True,
            crop_or_pad_enabled=True,
            crop_or_pad_target_shape=(32, 32, 1),
        )
        with pytest.raises(ValueError, match="whole acquisitions"):
            build_transform_chain(config, "train")
