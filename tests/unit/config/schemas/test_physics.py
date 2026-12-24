"""Unit tests for the ``physics:`` config block.

Scope note: this file guards the *advertised set* of physics knobs against the
implementation behind them. The schema layer cannot import ``infrastructure``
(the layer rule points inward only), so a field description naming a vocabulary
is an unenforced claim — exactly the shape of pitfall #15. A test can import
both sides, so the claim is checked here.
"""

from __future__ import annotations

import pytest

from spectramr.config.schemas.physics import DigitalTwinConfig


class TestProgressiveDegradationsAdvertisedSet:
    """``DigitalTwinConfig.progressive_degradations`` documents two banks of
    names. Both must exist, and the simulator must accept exactly what the
    description promises."""

    @staticmethod
    def _description() -> str:
        return DigitalTwinConfig.model_fields["progressive_degradations"].description

    def test_every_native_axis_named_in_the_description_exists(self) -> None:
        from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES

        text = self._description()
        missing = sorted(a for a in NATIVE_DEGRADATION_AXES if a not in text)
        assert not missing, (
            f"native axes absent from the advertised set: {missing}. The "
            "description enumerates all 14; adding an axis must update it."
        )

    def test_the_description_makes_no_registry_size_claim(self) -> None:
        """A registry count in the docs is wrong the moment the registry grows, so
        the description names the registry without counting it."""
        import re

        text = self._description()
        assert "infrastructure.physics.degradations" in text
        claims = re.findall(r"\b\d+\s+(?:keys|entries|operators)\b", text)
        assert not claims, f"progressive_degradations description counts the registry: {claims}"

    def test_registry_examples_in_the_description_are_real_keys(self) -> None:
        from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY

        text = self._description()
        cited = [
            "rigid_motion",
            "pulsatile_motion",
            "rician",
            "spike",
            "nyquist_ghost",
            "susceptibility",
            "t2star_blur",
            "partial_fourier",
        ]
        assert all(c in text for c in cited), "test's own citation list drifted"
        unknown = [c for c in cited if c not in DEGRADATION_REGISTRY]
        assert not unknown, (
            f"the description cites degradations the registry does not have: "
            f"{unknown} — an advertised knob with no implementation"
        )

    def test_default_is_reachable(self) -> None:
        """The shipped default must itself be constructible — it was, but only
        because all four names happened to be native."""
        from spectramr.infrastructure.physics.digital_twin.levels import known_degradation_axes

        known = known_degradation_axes()
        assert set(DigitalTwinConfig().progressive_degradations) <= known
        assert set(DigitalTwinConfig().degradation_ranges) <= known


class TestDataConsistencyNoiseVocabulary:
    """The schema must advertise the SHIPPED vocabulary, not the designed one (#1525).

    ``noise_type``'s description named ``'rician'`` for a long time; no DC layer
    has ever implemented it, and two of the three silently degraded such a value
    to Gaussian instead of raising.
    """

    def test_noise_type_description_does_not_advertise_an_unimplemented_model(self) -> None:
        from spectramr.config.schemas.physics import DataConsistencyConfig
        from spectramr.infrastructure.physics.dc_settings import SUPPORTED_NOISE_TYPES

        description = DataConsistencyConfig.model_fields["noise_type"].description or ""
        for shipped in SUPPORTED_NOISE_TYPES:
            assert shipped in description
        # 'rician' may be MENTIONED, but only as unimplemented.
        if "rician" in description:
            assert "never had an implementation" in description

    def test_default_noise_type_is_one_the_layers_implement(self) -> None:
        from spectramr.config.schemas.physics import DataConsistencyConfig
        from spectramr.infrastructure.physics.dc_settings import SUPPORTED_NOISE_TYPES

        assert DataConsistencyConfig().noise_type in SUPPORTED_NOISE_TYPES

    def test_noise_level_defaults_match_the_layer_defaults(self) -> None:
        """A divergence here is a silent default substitution once the knob is wired."""
        import inspect

        from spectramr.config.schemas.physics import DataConsistencyConfig
        from spectramr.infrastructure.physics.data_consistency import HardDataConsistency

        cfg = DataConsistencyConfig()
        params = inspect.signature(HardDataConsistency.__init__).parameters
        assert cfg.train_noise_level == params["train_noise_level"].default
        assert cfg.eval_noise_level == params["eval_noise_level"].default


class TestOODAccelerationRange:
    """``physics.digital_twin.ood_acceleration_range`` (VF review 2026-09-03)."""

    def test_default_is_absent(self) -> None:
        assert DigitalTwinConfig().ood_acceleration_range is None

    def test_an_ascending_range_above_one_is_kept_as_floats(self) -> None:
        cfg = DigitalTwinConfig(
            enabled=True,
            enable_undersampling=True,
            mask_axis="phase",
            ood_acceleration_range=[16, 32],
        )
        assert cfg.ood_acceleration_range == [16.0, 32.0]

    def test_a_range_on_a_twin_that_does_not_undersample_fails_at_load(self) -> None:
        """Planted violation: the shape 31 VF arms had as ``undersampling.out_of_distribution_range``."""
        import pytest

        with pytest.raises(ValueError, match="enable_undersampling is false"):
            DigitalTwinConfig(enabled=True, ood_acceleration_range=[16.0, 32.0])

    def test_a_range_on_a_disabled_twin_fails_at_load(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="`enabled` is false"):
            DigitalTwinConfig(
                enable_undersampling=True, mask_axis="phase", ood_acceleration_range=[16.0]
            )

    def test_an_empty_list_is_rejected(self) -> None:
        """Planted violation: a typo, not 'no rungs'."""
        import pytest

        with pytest.raises(ValueError, match="is empty"):
            DigitalTwinConfig(ood_acceleration_range=[])

    def test_a_rate_at_or_below_one_is_rejected(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="not above 1.0"):
            DigitalTwinConfig(ood_acceleration_range=[1.0, 16.0])

    def test_a_non_ascending_range_is_rejected(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="strictly ascending"):
            DigitalTwinConfig(ood_acceleration_range=[32.0, 16.0])
        with pytest.raises(ValueError, match="strictly ascending"):
            DigitalTwinConfig(ood_acceleration_range=[16.0, 16.0])

    def test_a_rung_at_or_below_the_training_acceleration_is_refused(self) -> None:
        """Planted violation: exp_vf_08 trains at R=8, so a rung of 8 is not out of distribution."""
        import pytest

        with pytest.raises(ValueError, match=r"rungs \[8\.0\] do not exceed the training"):
            DigitalTwinConfig(
                enabled=True,
                enable_undersampling=True,
                acceleration=8.0,
                ood_acceleration_range=[8.0, 12.0],
                mask_axis="phase",
            )


class TestTwinCenterFraction:
    """``physics.digital_twin.center_fraction``: the twin mask's ACS fraction."""

    def test_default_is_the_historical_hidden_value(self) -> None:
        assert DigitalTwinConfig().center_fraction == 0.08

    def test_out_of_range_is_refused(self) -> None:
        import pytest

        for bad in (0.0, 1.0):
            with pytest.raises(ValueError, match="center_fraction"):
                DigitalTwinConfig(center_fraction=bad)


class TestMaskAxisRequiredWhenUndersampling:
    """``physics.digital_twin.mask_axis`` has no default once the twin masks."""

    def test_unset_axis_on_an_undersampling_twin_fails_at_load(self) -> None:
        """Planted violation: the unset rows mask was the M4Raw readout."""
        with pytest.raises(ValueError, match=r"physics\.digital_twin\.mask_axis is unset"):
            DigitalTwinConfig(enabled=True, enable_undersampling=True, acceleration=4.0)

    def test_unset_axis_with_only_ood_rungs_fails_at_load(self) -> None:
        """Planted violation: OOD rungs mask even when the training rate is 1.0."""
        with pytest.raises(ValueError, match="'phase' or 'readout'"):
            DigitalTwinConfig(
                enabled=True,
                enable_undersampling=True,
                acceleration=1.0,
                ood_acceleration_range=[16.0],
            )

    def test_unset_axis_loads_when_the_twin_does_not_undersample(self) -> None:
        assert DigitalTwinConfig(enabled=True, acceleration=4.0).mask_axis is None
        assert DigitalTwinConfig(enable_undersampling=True, acceleration=1.0).mask_axis is None

    def test_declared_axis_loads(self) -> None:
        cfg = DigitalTwinConfig(enable_undersampling=True, acceleration=4.0, mask_axis="phase")
        assert cfg.mask_axis == "phase"


class TestApplyAtPredict:
    """``physics.data_consistency.apply_at_predict`` (predict-time hard DC)."""

    def test_defaults_to_off(self) -> None:
        from spectramr.config.schemas.physics import DataConsistencyConfig

        assert DataConsistencyConfig().apply_at_predict is False

    def test_loads_when_declared(self) -> None:
        from spectramr.config.schemas.physics import DataConsistencyConfig, PhysicsConfigSchema

        assert DataConsistencyConfig(apply_at_predict=True).apply_at_predict is True
        schema = PhysicsConfigSchema(data_consistency={"apply_at_predict": True})
        assert schema.data_consistency.apply_at_predict is True

    def test_an_unknown_value_is_refused(self) -> None:
        import pytest
        from pydantic import ValidationError

        from spectramr.config.schemas.physics import DataConsistencyConfig

        with pytest.raises(ValidationError):
            DataConsistencyConfig(apply_at_predict="maybe")

    def test_is_independent_of_enabled(self) -> None:
        """The knob is read by inference, not by the training-time layer."""
        from spectramr.config.schemas.physics import DataConsistencyConfig

        cfg = DataConsistencyConfig(enabled=False, apply_at_predict=True)
        assert cfg.apply_at_predict is True and cfg.enabled is False

    def test_the_description_states_the_two_contracts(self) -> None:
        from spectramr.config.schemas.physics import DataConsistencyConfig

        text = DataConsistencyConfig.model_fields["apply_at_predict"].description or ""
        assert "eval_noise_level" in text, "the noise-not-added rule must be stated"
        assert "DC_SSOT_KEYS" in text, "it is not a generator kwarg; say so"
        assert "raises" in text, "missing inputs raise, never skip"


class TestSeverityAxes:
    """``severity_axes`` gives a registry axis a physical range; one owner per axis."""

    def test_default_is_empty(self) -> None:
        assert DigitalTwinConfig().severity_axes == {}

    def test_dict_entries_validate_as_severity_axis(self) -> None:
        from spectramr.config.schemas.severity_axes import SeverityAxis

        cfg = DigitalTwinConfig(
            progressive_degradations=["cartesian_undersamp"],
            severity_axes={"cartesian_undersamp": {"start": 2, "end": 16, "schedule": "log"}},
        )
        assert isinstance(cfg.severity_axes["cartesian_undersamp"], SeverityAxis)

    def test_bad_shape_raises(self) -> None:
        with pytest.raises(ValueError, match="start and end must differ"):
            DigitalTwinConfig(severity_axes={"rician": {"start": 1.0, "end": 1.0}})

    @pytest.mark.parametrize("field", ["degradation_ranges", "degradation_schedules"])
    def test_overlap_with_degradation_ranges_raises(self, field: str) -> None:
        other = {"rician": (0.2, 1.0)} if field == "degradation_ranges" else {"rician": "step"}
        with pytest.raises(ValueError, match=rf"rician.*{field}"):
            DigitalTwinConfig(
                progressive_degradations=["rician"],
                severity_axes={"rician": {"start": 0.01, "end": 0.2}},
                **{field: other},
            )


class TestDegradationKnobOwners:
    """Shape rules are refused at load; registry-dependent names belong to ``twin_levels``."""

    @pytest.mark.parametrize("bad", [(0.5, 0.2), (-0.1, 1.0), (0.0, 1.5)])
    def test_a_range_outside_the_unit_interval_is_refused_at_load(self, bad) -> None:
        with pytest.raises(ValueError, match="0 <= vmin <= vmax <= 1"):
            DigitalTwinConfig(degradation_ranges={"motion": bad})

    def test_the_overlap_rule_runs_once_per_load(self, monkeypatch) -> None:
        import spectramr.config.schemas.physics as physics_schema

        calls: list[object] = []
        real = physics_schema.reject_severity_overlap

        def counting(*args, **kwargs):
            calls.append(args)
            return real(*args, **kwargs)

        monkeypatch.setattr(physics_schema, "reject_severity_overlap", counting)
        with pytest.raises(ValueError, match="one owner per axis"):
            DigitalTwinConfig(
                progressive_degradations=["rician"],
                severity_axes={"rician": {"start": 0.01, "end": 0.2}},
                degradation_ranges={"rician": (0.2, 1.0)},
            )
        assert len(calls) == 1

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("progressive_degradations", ["b_0"]),
            ("degradation_ranges", {"b_0": (0.0, 1.0)}),
            ("degradation_schedules", {"b_0": "linear"}),
            ("severity_axes", {"b_0": {"start": 0.0, "end": 1.0}}),
        ],
    )
    def test_an_unknown_axis_loads_and_the_owner_refuses_it(self, field, value) -> None:
        """The schema stays registry-free; ``validate_degradation_knobs`` refuses the name."""
        from spectramr.infrastructure.physics.twin_levels import validate_degradation_knobs

        twin = DigitalTwinConfig(**({"progressive_degradations": []} | {field: value}))
        with pytest.raises(ValueError, match="b_0"):
            validate_degradation_knobs(
                progressive_degradations=twin.progressive_degradations,
                degradation_ranges=twin.degradation_ranges,
                degradation_schedules=twin.degradation_schedules,
                severity_axes=twin.severity_axes,
            )

    def test_the_schema_imports_nothing_from_infrastructure(self) -> None:
        import ast
        import inspect

        import spectramr.config.schemas.physics as physics_schema

        tree = ast.parse(inspect.getsource(physics_schema))
        imported = [
            n.module
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.module is not None
        ] + [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not [m for m in imported if m.startswith("spectramr.infrastructure")]


class TestMarkerTypeAdvertisedSet:
    """``marker_type`` admits exactly the shapes the embedder builds, ``none`` included."""

    def test_schema_matches_the_embedder_builders(self) -> None:
        import typing

        from spectramr.infrastructure.physics.digital_twin.fiducials import _MARKER_BUILDERS

        advertised = set(typing.get_args(DigitalTwinConfig.model_fields["marker_type"].annotation))
        assert advertised == set(_MARKER_BUILDERS)

    def test_none_embeds_no_marker(self) -> None:
        import torch

        from spectramr.infrastructure.physics.digital_twin.fiducials import CornerFiducialEmbedder

        assert DigitalTwinConfig(marker_type="none").marker_type == "none"
        emb = CornerFiducialEmbedder(im_size=(16, 16), marker_type="none")
        anatomy = torch.randn(2, 3, 16, 16, dtype=torch.complex64)
        joint, _ = emb(anatomy)
        assert emb.marker_mask.sum() == 0
        assert torch.equal(joint, anatomy)


class TestNoiseSigmaSource:
    def test_default_is_the_layer_estimate(self) -> None:
        from spectramr.config.schemas.physics import DataConsistencyConfig

        assert DataConsistencyConfig().noise_sigma_source == "estimate"

    def test_an_unknown_source_is_refused(self) -> None:
        from pydantic import ValidationError

        from spectramr.config.schemas.physics import DataConsistencyConfig

        with pytest.raises(ValidationError):
            DataConsistencyConfig(noise_sigma_source="per_scan")

    def test_the_schema_literal_mirrors_the_owner(self) -> None:
        from typing import get_args

        from spectramr.config.schemas.physics import DataConsistencyConfig
        from spectramr.infrastructure.physics.coil_basis import NOISE_SIGMA_SOURCES

        annotation = DataConsistencyConfig.model_fields["noise_sigma_source"].annotation
        assert set(get_args(annotation)) == NOISE_SIGMA_SOURCES

    def test_whitened_is_legal_in_the_block(self) -> None:
        """The pairing with data.coils.whitening is a cross-block rule on TrainingSettings."""
        from spectramr.config.schemas.physics import DataConsistencyConfig

        assert DataConsistencyConfig(noise_sigma_source="whitened").noise_sigma_source == "whitened"


def test_data_consistency_default_method_is_a_valid_dc_method() -> None:
    """The schema default must be a member of the one generator-valid set."""
    from spectramr.config.schemas.physics import DataConsistencyConfig
    from spectramr.infrastructure.physics.data_consistency import VALID_DC_METHODS

    assert DataConsistencyConfig().method in VALID_DC_METHODS


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"method": "dual_echo", "b1_range": (0.9, 1.1)}, "read only by"),
        ({"method": "mrf", "b1_range": (0.0, 1.1)}, "0 < lo <= hi"),
        ({"method": "afi", "b1_range": (1.2, 1.1)}, "0 < lo <= hi"),
        ({"method": "mrf", "temporal_noise_std": 0.1}, "lowrank_temporal"),
        ({"method": "lowrank_temporal", "temporal_noise_std": 0.0}, "greater than 0"),
    ],
)
def test_multi_acquisition_knobs_refuse_what_no_method_reads(kw: dict, match: str) -> None:
    from spectramr.config.schemas.physics import MultiAcquisitionConfig

    with pytest.raises(ValueError, match=match):
        MultiAcquisitionConfig(enabled=True, **kw)


def test_multi_acquisition_knobs_accept_their_readers() -> None:
    from spectramr.config.schemas.physics import MultiAcquisitionConfig

    mrf = MultiAcquisitionConfig(enabled=True, method="mrf", b1_range=(0.95, 1.05))
    assert mrf.b1_range == (0.95, 1.05)
    lowrank = MultiAcquisitionConfig(enabled=True, method="lowrank_temporal", temporal_noise_std=0.2)
    assert lowrank.temporal_noise_std == 0.2


class TestCoilCalibrationRegion:
    """``calibration_region`` advertises exactly the regions the calibration implements."""

    def test_the_advertised_set_is_the_implemented_set(self) -> None:
        from typing import get_args

        from spectramr.config.schemas.physics import CoilEstimationConfig
        from spectramr.infrastructure.physics.calibration_core import CALIBRATION_REGIONS

        field = CoilEstimationConfig.model_fields["calibration_region"]
        assert get_args(field.annotation) == CALIBRATION_REGIONS
        assert field.default == "full_input_acs"

    def test_an_unknown_region_is_rejected_at_load(self) -> None:
        from pydantic import ValidationError

        from spectramr.config.schemas.physics import CoilEstimationConfig

        with pytest.raises(ValidationError):
            CoilEstimationConfig(calibration_region="core")
