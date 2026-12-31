"""Transform-chain signatures and the train<->infer parity gate.

``enforce_train_infer_parity`` is the single implementation of the
``data.modes.infer.strict_train_parity`` check. It used to exist twice: once
inline in ``pipelines/infer.py`` (live, untested) and once in
``DataPipelineDirector.build_inference_handle`` (dead, carrying the entire
test suite). Behavioural coverage of the gate itself lives in
``tests/unit/data/test_strict_train_parity_enforcement.py``; this file covers
the signature primitives.
"""

from __future__ import annotations

import pytest

from spectramr.data.chain.signature import (
    compute_infer_signature,
    compute_transform_signature,
    diff_signatures,
)


def _settings():
    from spectramr.config.schemas.data import DataConfigSchema

    class _Settings:
        def __init__(self):
            self.data = DataConfigSchema()
            self.undersampling = None

    return _Settings()


def test_diff_signatures_equal_is_none() -> None:
    assert diff_signatures("a" * 64, "a" * 64) is None


def test_diff_signatures_both_none_is_none() -> None:
    """No signature at either end ⇒ no constraint to enforce."""
    assert diff_signatures(None, None) is None


def test_diff_signatures_missing_train_side_reports_missing() -> None:
    """A pre-Phase-2 checkpoint must be named as such, not silently passed."""
    msg = diff_signatures(None, "b" * 64)
    assert msg is not None and "missing" in msg


def test_diff_signatures_divergence_names_both_sides() -> None:
    msg = diff_signatures("a" * 64, "b" * 64)
    assert msg is not None
    assert "aaaaaaaa" in msg and "bbbbbbbb" in msg


def test_compute_infer_signature_is_deterministic() -> None:
    """Two computations over the same config agree."""
    first = compute_infer_signature(_settings())
    second = compute_infer_signature(_settings())
    assert first == second
    assert len(first) == 64


def test_compute_infer_signature_tracks_the_config() -> None:
    """A config change must move the signature, or parity cannot detect drift.

    Guards the premise the whole gate rests on: a signature that ignored the
    config would compare equal forever and the check would be decorative.
    """
    from spectramr.config.schemas.data import DataConfigSchema, DataSamplingConfigSchema

    baseline = compute_infer_signature(_settings())

    class _Changed:
        def __init__(self):
            self.data = DataConfigSchema(sampling=DataSamplingConfigSchema(patch_size=(16, 16, 1)))
            self.undersampling = None

    assert compute_infer_signature(_Changed()) != baseline


def test_the_signature_sees_the_digital_twin_and_stays_deterministic() -> None:
    """``physics`` used to be dropped on the way to the builder, so a twin arm's
    signature equalled the no-twin one."""
    from spectramr.config.schemas.data import DataConfigSchema
    from spectramr.config.schemas.physics import PhysicsConfigSchema

    def _twin():
        s = _settings()
        # The twin refuses to guess which plane dim is the phase encode.
        s.data = DataConfigSchema(acquisition={"phase_encode_axis": -1, "acquired_pe_lines": 32})
        s.physics = PhysicsConfigSchema(digital_twin={"apply_as_transform": True})
        return s

    first = compute_infer_signature(_twin())
    assert first == compute_infer_signature(_twin())
    assert first != compute_infer_signature(_settings())


def test_the_acquired_extent_stamp_leaves_the_signature_unchanged() -> None:
    import spectramr.data.plane as tio
    from spectramr.data.chain.signature import compute_transform_signature
    from spectramr.data.plane.project.acquired_extent import (
        RefuseSpatialAugmentationOfPaddedSlice,
        StampAcquiredExtent,
    )

    chain = [tio.RescaleIntensity(out_min_max=(0, 1))]
    stamped = [StampAcquiredExtent(), *chain, RefuseSpatialAugmentationOfPaddedSlice()]
    assert compute_transform_signature(tio.Compose(stamped)) == compute_transform_signature(
        tio.Compose(chain)
    )


def test_an_auto_patch_has_a_signature_at_training_start() -> None:
    settings = _settings()
    sampling = settings.data.sampling.model_copy(update={"patch_size": "auto"})
    settings.data = settings.data.model_copy(update={"sampling": sampling})
    assert compute_infer_signature(settings) == compute_infer_signature(settings)


def test_the_gated_keys_change_the_signature() -> None:
    from spectramr.data.chain.signature import compute_transform_signature
    from spectramr.data.plane.project.ulf_noise_gate import NoiseGateTransform

    assert compute_transform_signature([NoiseGateTransform(("input",))]) != (
        compute_transform_signature([NoiseGateTransform(("target",))])
    )


def _chain(*names):
    return [type(name, (), {})() for name in names]


@pytest.mark.parametrize("between", [(), ("BundleMultiEcho",)])
def test_reading_positions_before_the_reset_keeps_the_signature_of_a_checkpoint(between) -> None:
    reset, lay = "EnsureSpatialConsistency", "_ResampleToReferenceTransform"
    trained = compute_transform_signature(_chain("CoilWhitening", reset, *between, lay, "CropOrPad", reset))
    now = compute_transform_signature(_chain("CoilWhitening", *between, lay, reset, "CropOrPad", reset))
    assert now == trained


def test_a_resample_that_changes_the_input_gets_a_signature_of_its_own() -> None:
    reset = "EnsureSpatialConsistency"
    before = compute_transform_signature(_chain(reset, "Resample"))
    assert compute_transform_signature(_chain("Resample", reset)) != before
