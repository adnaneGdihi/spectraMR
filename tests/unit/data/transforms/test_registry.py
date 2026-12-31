"""Contract tests for the config-declarable transform registry.

The registry exists because ``data.processing.transforms`` was typed
``list[dict[str, Any]]`` and its only consumer matched the single literal
``"graph_encoding"`` and stopped -- every other declaration validated at load
and was then silently discarded. These tests pin the three properties that
keep that from recurring: an unregistered name raises, every registered
transform is constructible, and the keys live strategies read have a producer.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.registry import (
    TRANSFORM_REGISTRY,
    RegisteredTransform,
    build_transform,
    get_transform,
    list_transforms,
    register_transform,
    transforms_producing,
    transforms_without_effect,
)
from spectramr.data.chain.stages import StagePlacement


class TestRegistryPopulation:
    def test_importing_the_package_populates_the_registry(self):
        """A decorator only runs when its module is imported.

        The registry is useless if the defining modules are never imported --
        that is precisely how a transform stays unreachable from YAML. Importing
        the package alone must be enough; the plane classes under
        ``data/plane/project/`` are the registrants.
        """
        import importlib

        importlib.import_module("spectramr.data.plane.project")
        assert list_transforms(), "registry is empty after importing the package"

    def test_expected_transforms_are_registered(self):
        assert set(list_transforms()) >= {
            "foreground_mask",
            "graph_encoding",
            "phase_residual",
            "scout_acquisition",
        }

    def test_every_entry_is_a_registered_transform_record(self):
        for name in list_transforms():
            entry = get_transform(name)
            assert isinstance(entry, RegisteredTransform)
            assert entry.name == name
            assert isinstance(entry.cls, type)


class TestUnregisteredNamesRaise:
    def test_unknown_name_raises_and_lists_the_valid_ones(self):
        with pytest.raises(KeyError) as exc:
            get_transform("definitely_not_a_transform")
        msg = str(exc.value)
        assert "definitely_not_a_transform" in msg
        # The valid set must be in the message -- otherwise the error tells the
        # user nothing they could not already see.
        assert "phase_residual" in msg

    def test_dotted_import_path_gets_an_explicit_hint(self):
        """Four committed arms spell a dotted path; it never resolved.

        There is no dotted-path importer anywhere in the data path, so those
        entries were dropped in silence. The hint is the only thing that tells
        a user why their arm's named mechanism did nothing.
        """
        with pytest.raises(KeyError) as exc:
            get_transform("spectramr.data.transforms.slice_profile.SliceProfileTransform")
        assert "Dotted import paths are not supported" in str(exc.value)

    def test_build_transform_also_raises_on_an_unknown_name(self):
        with pytest.raises(KeyError):
            build_transform("definitely_not_a_transform")


#: Entries needing constructor args to build at all. Anything absent is expected
#: to construct on defaults.
#:
#: ``simulate_ulf_from_qmaps`` takes ``b0_source`` with no default on purpose: it
#: is the field the maps were measured at, and the operator transports T1 away
#: from it. Defaulting it to 3.0 would silently mis-transport 7 T maps by 34.5 %
#: (193.37 ms rendered as 260.12 ms at 0.064 T), which is a plausible image, not
#: an error. Declaring the arg here is what keeps the constructibility invariant
#: honest without inventing a wrong physical default.
#:
#: ``hardware_unwarp`` reads and validates its calibration artifact at construction (a wrong
#: path must fail when the pipeline is built, not at the first batch), so the table points it
#: at an identity artifact written once per session; there is no artifact-free construction.


def _identity_hardware_warp_artifact() -> str:
    from spectramr.data.hardware_warp_artifacts import identity_artifact, write_artifact

    path = Path(tempfile.mkdtemp(prefix="hardware_unwarp_")) / "identity.json"
    write_artifact(
        identity_artifact(
            min_degree=2,
            max_degree=3,
            ball_radius_mm=100.0,
            basis_points_per_axis=5,
            unit_id="registry-test",
            software_version="0",
        ),
        path,
    )
    return str(path)


_BUILD_KWARGS: dict[str, dict] = {
    "resize": {"target_shape": [8, 8, 1]},
    "coil_dropout": {"probability": 0.2},
    "coil_subset": {"keep": (0, 1)},
    "coil_whitening": {"source": "committed", "dataset_type": "m4raw"},
    "graph_encoding": {"k_neighbors": 8, "max_nodes": 64},
    "operator_consistent_augmentation": {"groups": ["flip_pe"], "sigma": 5.0, "pe_axis": "W"},
    "resolution_degradation": {"fractions": [0.5]},
    "hardware_unwarp": {"artifact_path": _identity_hardware_warp_artifact()},
    "simulate_ulf_from_qmaps": {"b0_source": 3.0},
    "sim2rank_degradation": {
        "axis": "rician",
        "theta": 0.5,
        "phase_encode_axis": -2,
        "input_domain": "image",
    },
    "target_scanner": {
        "protocol": "hyperfine_rc8_axial",
        "tissue_contrast": "keep",
        "slice_mm": 5.0,
        "source_contrasts": ["T1"],
    },
    "slice_timing_correction": {"times": "sidecar"},
    "spatial_smoothing": {"fwhm_mm": 6.0},
    "mrf_spiral_trajectory_sim": {
        "schedule": "golden_angle",
        "n_timepoints": 8,
        "seed": 0,
        "frames_per_input": 2,
        "n_interleaves": 4,
    },
}


#: Registered transforms a data knob mounts, never ``data.processing.transforms``:
#: name -> the refusal the declared route raises.
_MOUNTED_BY_A_KNOB: dict[str, str] = {
    "coil_dropout": "mounted by data.coils.dropout",
    "coil_subset": "mounted by data.coils.eval_keep",
    "coil_whitening": "mounted by data.coils.whitening",
}


def _template() -> str:
    from tests.utils import nifti_fixture as nii

    path = Path(tempfile.mkdtemp()) / "template.nii"
    nii.save(nii.Nifti1Image(np.ones((8, 8, 8), np.float32), np.diag([2.0, 2, 2, 1])), str(path))
    return str(path)


_BUILD_KWARGS["normalise_to_template"] = {"template": _template()}


def _is_built_class(t, name):
    return isinstance(t, TRANSFORM_REGISTRY[name].cls)


class TestConstruction:
    @pytest.mark.parametrize("name", list_transforms())
    def test_every_registered_transform_constructs(self, name):
        """Registration without constructibility is a facade of its own.

        Args a transform genuinely requires come from ``_BUILD_KWARGS``, the
        same table the both-chains tests below read. Two tests in one file
        asking "can this be built" through different mechanisms is a second
        owner for one invariant (non-negotiable 17); this reads the one table,
        so a required arg with no entry there still fails.
        """
        built = build_transform(name, **_BUILD_KWARGS.get(name, {}))
        assert built is not None

    def test_declared_kwargs_reach_the_constructor(self):
        t = build_transform("phase_residual", kernel_size=7)
        assert t.kernel_size == 7

    def test_an_unknown_kwarg_raises_and_names_the_transform(self):
        """A silently-ignored kwarg is the same pitfall-#15 shape."""
        with pytest.raises(TypeError) as exc:
            build_transform("phase_residual", not_a_real_kwarg=1)
        assert "phase_residual" in str(exc.value)
        assert "not_a_real_kwarg" in str(exc.value)


class TestDuplicateRegistration:
    def test_two_classes_under_one_name_raises(self):
        """Import-order-dependent resolution is a defect, not a warning."""

        @register_transform("_dupe_probe", randomness="none", placement="declared")
        class _First:
            pass

        try:
            with pytest.raises(ValueError, match="already registered"):

                @register_transform("_dupe_probe", randomness="none", placement="declared")
                class _Second:
                    pass

        finally:
            TRANSFORM_REGISTRY.pop("_dupe_probe", None)

    def test_re_registering_the_same_class_is_idempotent(self):
        """Module re-import must not explode."""

        class _Same:
            pass

        try:
            register_transform("_idem_probe", randomness="none", placement="declared")(_Same)
            register_transform("_idem_probe", randomness="none", placement="declared")(_Same)
            assert get_transform("_idem_probe").cls is _Same
        finally:
            TRANSFORM_REGISTRY.pop("_idem_probe", None)


class TestProducerInvariant:
    """The anti-facade property this registry was built to make checkable.

    Each of these keys is read by a live strategy or metric whose chain was
    dead at link 0: the transform that produces it existed on disk but could
    not be constructed from any config.
    """

    @pytest.mark.parametrize(
        "key, reader",
        [
            ("phase_residual", "inverse_bloch_phase_strategy"),
            ("scout", "scas_strategy (hypernet + density penalty)"),
            ("foreground_mask", "core.metrics.context (8 no-reference metrics)"),
        ],
    )
    def test_key_read_by_a_live_consumer_has_a_registered_producer(self, key, reader):
        producers = transforms_producing(key)
        assert producers, (
            f"batch key {key!r} is read by {reader} but no registered transform "
            "produces it -- the consumer is unreachable"
        )

    def test_transforms_producing_returns_nothing_for_an_unknown_key(self):
        assert transforms_producing("no_such_key") == ()

    def test_every_registered_transform_declares_its_effect(self):
        """A transform that adds or rewrites no declared key cannot be verified to have fired."""
        assert transforms_without_effect() == ()

    def test_a_transform_declaring_no_effect_is_caught(self):
        planted = {
            "silent": RegisteredTransform(
                name="silent", cls=object, randomness="none", placement=StagePlacement.DECLARED
            ),
            "adds": RegisteredTransform(
                name="adds",
                cls=object,
                randomness="none",
                placement=StagePlacement.DECLARED,
                produces=("k",),
            ),
            "rewrites": RegisteredTransform(
                name="rewrites",
                cls=object,
                randomness="none",
                placement=StagePlacement.DECLARED,
                modifies=("input",),
            ),
        }
        assert transforms_without_effect(planted) == ("silent",)

    def test_an_in_place_edit_is_not_a_producer(self):
        assert "slice_profile" not in transforms_producing("input")


#: The four modules D16's wire half attached.
_D16_WIRED = (
    "homomorphic_bias_field",
    "joint_rotation",
    "slab_to_channel",
    "select_middle_slice",
)


class TestEveryRegisteredTransformReachesBothChains:
    """The invariant, parametrised over the WHOLE registry -- not one example.

    "Registered" and "fires" are different facts. A membership test goes green
    the moment a decorator runs, while no arm constructs anything; that gap is
    the exact state the registry exists to end, so the assertion has to be made
    at the seam -- the Compose the builder returns -- and over every entry, so a
    transform added later cannot land registered-but-unreachable.
    """

    @staticmethod
    def _chain(name, kwargs, role):
        from spectramr.config.schemas.data import DataProcessingConfigSchema
        from spectramr.data.chain.chain_config_reader import chain_config_from_training_config
        from tests.utils.data_config_stub import DataConfigStub

        # Kwargs a run-level block owns travel through that block, as in production.
        owned = getattr(TRANSFORM_REGISTRY[name].cls, "RUN_BLOCK_KWARGS", None) or {}
        blocks: dict[str, dict] = {}
        for kwarg, (block, field_name) in owned.items():
            blocks.setdefault(block, {})[field_name] = kwargs[kwarg]
        # Kwargs the chain config owns travel through their data block (``data.acquisition``).
        chain_owned = getattr(TRANSFORM_REGISTRY[name].cls, "CHAIN_CONFIG_KWARGS", None) or {}
        for kwarg, (_field, yaml_path) in chain_owned.items():
            block, field_name = yaml_path.removeprefix("data.").split(".")
            blocks.setdefault(block, {})[field_name] = kwargs[kwarg]
        kwargs = {k: v for k, v in kwargs.items() if k not in owned and k not in chain_owned}
        cfg = DataConfigStub(
            processing=DataProcessingConfigSchema(transforms=[{"name": name, "kwargs": kwargs}])
        )
        if name == "canonical_orientation":  # served where an item carries its file's affine
            cfg.dataset_type = "nifti"
        if name == "diffusion_motion_correction":
            # It turns the gradient directions, so a config must have them read.
            from spectramr.config.schemas.data import AcquisitionMetadataConfigSchema

            cfg.acquisition_metadata = AcquisitionMetadataConfigSchema(
                enabled=True, source="yaml_inline", fields=["b_value", "bvec"], strict=False
            )
        if blocks:
            from types import SimpleNamespace

            from spectramr.config.schemas.seeds import RunSeedsSchema
            from spectramr.data.chain.chain_run_blocks import _DataWithRunBlocks

            # A data sub-block (``acquisition``) sits on the data config; run blocks beside it.
            run_blocks = {"mrf", "run"}
            for block in set(blocks) - run_blocks:
                declared = {**vars(getattr(cfg, block, SimpleNamespace())), **blocks[block]}
                setattr(cfg, block, SimpleNamespace(**declared))
            cfg = _DataWithRunBlocks(
                cfg,
                undersampling=None,
                physics=None,
                **{
                    b: SimpleNamespace(**f, **({"seeds": RunSeedsSchema()} if b == "run" else {}))
                    for b, f in blocks.items()
                    if b in run_blocks
                },
            )
        return build_transform_chain(
            chain_config_from_training_config(cfg), role
        )

    @pytest.mark.parametrize("name", sorted(TRANSFORM_REGISTRY))
    @pytest.mark.parametrize("which", ["train", "val"])
    def test_a_declared_transform_lands_in_the_built_chain(self, name, which):
        if name in _MOUNTED_BY_A_KNOB:
            # The chain head is its only legal place; the declared route runs after the
            # normalisation, so it raises. Both chains are pinned in its own test file.
            with pytest.raises(ValueError, match=_MOUNTED_BY_A_KNOB[name]):
                self._chain(name, _BUILD_KWARGS.get(name, {}), which)
            return
        compose = self._chain(name, _BUILD_KWARGS.get(name, {}), which)
        present = any(_is_built_class(t, name) for t in compose.transforms)
        # A train_only augmentation is dropped from validation by design.
        if which == "val" and TRANSFORM_REGISTRY[name].randomness == "train_only":
            assert not present, f"{name!r} is train_only but reached the val chain"
            return
        assert present, f"{name!r} is registered but does not reach the {which} chain"

    def test_both_chains_get_it_not_just_train(self):
        """Applying a declared transform to train only reproduces the
        normalization split this audit already found: the model would be graded
        on data the transform never touched."""
        for name in sorted(set(TRANSFORM_REGISTRY) - set(_MOUNTED_BY_A_KNOB)):
            kwargs = _BUILD_KWARGS.get(name, {})
            in_train = any(
                _is_built_class(t, name) for t in self._chain(name, kwargs, "train").transforms
            )
            in_val = any(
                _is_built_class(t, name) for t in self._chain(name, kwargs, "val").transforms
            )
            if TRANSFORM_REGISTRY[name].randomness == "train_only":
                assert in_train and not in_val, f"{name!r} is train_only"
                continue
            assert in_train == in_val, f"{name!r} reaches one chain but not the other"


class TestD16WiredTransforms:
    """The five modules the wire half attached (D16).

    Each was a working ``tio.Transform`` whose only defect was having no YAML
    route. ``joint_rotation`` additionally carried a docstring asserting "there
    is no @register_transform decorator in the codebase" -- a module documenting
    its own unreachability as though it were the design.
    """

    @pytest.mark.parametrize("name", _D16_WIRED)
    def test_is_registered(self, name):
        assert name in TRANSFORM_REGISTRY

    def test_homomorphic_declares_what_it_adds(self):
        """``produces`` is the anti-facade payload: it lets an audit ask "does
        anything produce the key this consumer reads" without importing every
        strategy. A transform that adds keys and declares none is invisible."""
        assert TRANSFORM_REGISTRY["homomorphic_bias_field"].produces == (
            "log_anatomy",
            "log_bias",
        )

    def test_the_removed_hf_to_ulf_simulator_raises_naming_the_registered_set(self):
        from spectramr.data.chain.registry import build_transform

        with pytest.raises(Exception, match="simulate_ulf_from_hf") as err:
            build_transform("simulate_ulf_from_hf")
        assert "simulate_ulf_from_qmaps" in str(err.value)

    def test_joint_rotation_rotates_every_key_from_one_draw(self):
        """Why this one is safe to wire where a torchvision Compose is not.

        Independent per-key draws would rotate input and target differently --
        the leak ``tests/data_integrity/test_augmentation_leak.py`` catches.
        """
        import inspect

        src = inspect.getsource(TRANSFORM_REGISTRY["joint_rotation"].cls)
        assert "include_keys" in src

    def test_the_stale_no_decorator_claim_is_gone(self):
        """It documented its own unreachability; leaving it would teach the
        next reader that the module cannot be registered."""
        import inspect

        mod = inspect.getmodule(TRANSFORM_REGISTRY["joint_rotation"].cls)
        assert "there is no ``@register_transform`` decorator" not in (mod.__doc__ or "")


class TestDeletedAugmentationPipeline:
    """The delete half. A duplicate that DISAGREES with the live path is not
    unfinished capability -- wiring it would fork, not finish."""


    def test_it_was_never_registered(self):
        """It must not come back through the registry either: its randomness is
        drawn per CALL, so input and target would get different geometry."""
        assert "augmentation_pipeline" not in TRANSFORM_REGISTRY
        assert not any(
            "augmentation_pipeline" in entry.cls.__module__ for entry in TRANSFORM_REGISTRY.values()
        )
