"""Enforce ``data.modes.infer.strict_train_parity`` at inference load.

When the flag is true and the checkpoint's recorded transform signature
diverges from the chain the current YAML resolves to, the load must be
refused rather than silently producing wrong-norm / wrong-shape tensors
(CLAUDE.md #9).

These tests previously drove ``DataPipelineDirector.build_inference_handle``,
which had zero production callers -- so the suite was green over a dead copy
while the live enforcement in ``pipelines/infer.py`` had no coverage at all.
Both now route through the single implementation,
:func:`spectramr.data.chain.signature.enforce_train_infer_parity`.
"""

from __future__ import annotations

import pytest


def _make_minimal_settings(strict: bool = True):
    """A TrainingSettings-shaped stand-in with strict_train_parity set."""
    from spectramr.config.schemas.data import (
        DataConfigSchema,
        DataModesSchema,
        ModeConfigSchema,
        ModeSamplerSchema,
    )

    data = DataConfigSchema(
        modes=DataModesSchema(
            infer=ModeConfigSchema(
                sampler=ModeSamplerSchema(type="full"),
                strict_train_parity=strict,
            )
        )
    )

    class _Settings:
        def __init__(self, data_cfg):
            self.data = data_cfg
            # Phase 11 spelling. The proxy inside compute_infer_signature
            # reads `undersampling`; naming it `acceleration` here is how an
            # earlier version of this suite silently tested nothing.
            self.undersampling = None

    return _Settings(data)


def test_strict_parity_raises_when_signature_diverges() -> None:
    """A bogus checkpoint signature must refuse the load."""
    from spectramr.data.chain.signature import enforce_train_infer_parity

    settings = _make_minimal_settings(strict=True)
    with pytest.raises(RuntimeError, match="strict_train_parity"):
        enforce_train_infer_parity(settings, "0" * 64)


def test_strict_parity_succeeds_when_signatures_match() -> None:
    """The signature the checker computes is the one it accepts."""
    from spectramr.data.chain.signature import (
        compute_infer_signature,
        enforce_train_infer_parity,
    )

    settings = _make_minimal_settings(strict=True)
    expected = compute_infer_signature(settings)

    returned = enforce_train_infer_parity(settings, expected)
    assert returned == expected


def test_strict_parity_off_skips_check_even_with_bad_signature() -> None:
    """strict_train_parity=false ⇒ the checkpoint signature is not enforced."""
    from spectramr.data.chain.signature import enforce_train_infer_parity

    settings = _make_minimal_settings(strict=False)
    # Must not raise despite a deliberately wrong signature.
    assert enforce_train_infer_parity(settings, "0" * 64)


def test_strict_parity_with_none_checkpoint_signature_raises() -> None:
    """A pre-Phase-2 checkpoint records no signature, so it cannot satisfy
    parity -- the user must opt out explicitly rather than be waved through."""
    from spectramr.data.chain.signature import enforce_train_infer_parity

    settings = _make_minimal_settings(strict=True)
    with pytest.raises(RuntimeError, match="missing"):
        enforce_train_infer_parity(settings, None)


def test_infer_pipeline_calls_the_shared_enforcement() -> None:
    """The live pipeline must route through the shared checker.

    Asserting the seam, not the unit: the defect this suite exists to prevent
    is a second, divergent copy of the parity check -- which is exactly what
    the deleted director method was.
    """
    import inspect

    from spectramr.pipelines import infer_model

    src = inspect.getsource(infer_model.load_checked)
    assert "load_checked(" in inspect.getsource(infer_model.load_model)
    code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("#"))
    assert "enforce_train_infer_parity(" in code, (
        "load_checked no longer calls the shared parity checker"
    )
    assert "diff_signatures(" not in code, (
        "load_model re-inlined the parity comparison; it must "
        "delegate to enforce_train_infer_parity so there is one implementation"
    )


def _with_undersampling(settings, base_acceleration: float):
    """The same arm with its val chain's loader mask changed: a planted train/infer divergence."""
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema

    settings.undersampling = AccelerationConfigSchema(base_acceleration=base_acceleration)
    return settings


def _with_image_normalization(settings, normalization_type: str, **kwargs):
    """The same arm with its image normalization changed: a planted train/infer divergence."""
    processing = settings.data.processing.model_copy(
        update={"normalization_type": normalization_type, "normalization_kwargs": kwargs}
    )
    settings.data = settings.data.model_copy(update={"processing": processing})
    return settings


def test_planted_chain_mismatch_under_strict_raises_at_load(tmp_path) -> None:
    """Training stamped one val chain; inference resolves another: refuse the load."""
    from spectramr.data.chain.signature import (
        compute_infer_signature,
        enforce_train_infer_parity,
    )
    from spectramr.infrastructure.checkpointing.restore import read_transform_signature
    from tests.fixtures.run_state_files import write_run_state

    trained = _make_minimal_settings(strict=True)
    stamped = compute_infer_signature(trained)
    ckpt = write_run_state(tmp_path / "best.pt", {"generator": {}}, transform_signature=stamped)

    # A pure divide: the only percentile normaliser legal on a k-space-serving arm.
    drifted = _with_image_normalization(
        _make_minimal_settings(strict=True), "percentile", clamp=False
    )
    assert compute_infer_signature(drifted) != stamped
    with pytest.raises(RuntimeError, match="strict_train_parity"):
        enforce_train_infer_parity(drifted, read_transform_signature(ckpt))


def test_matching_chain_under_strict_passes_at_load(tmp_path) -> None:
    from spectramr.data.chain.signature import (
        compute_infer_signature,
        enforce_train_infer_parity,
    )
    from spectramr.infrastructure.checkpointing.restore import read_transform_signature
    from tests.fixtures.run_state_files import write_run_state

    settings = _with_undersampling(_make_minimal_settings(strict=True), 4.0)
    ckpt = write_run_state(
        tmp_path / "best.pt",
        {"generator": {}},
        transform_signature=compute_infer_signature(settings),
    )
    assert enforce_train_infer_parity(settings, read_transform_signature(ckpt))


def test_a_checkpoint_without_a_stamp_reads_as_none(tmp_path) -> None:
    """A pre-X6 checkpoint records nothing, so strict parity refuses it (see the test above)."""
    from spectramr.infrastructure.checkpointing.restore import read_transform_signature
    from tests.fixtures.run_state_files import write_run_state

    ckpt = write_run_state(tmp_path / "best.pt", {"generator": {}})
    assert read_transform_signature(ckpt) is None


def test_build_meta_carries_the_signature() -> None:
    from spectramr.infrastructure.checkpointing.payload import build_meta
    from tests.fixtures.manifest_stub import stub_manifest

    meta = build_meta(
        role="step",
        reason="periodic",
        epoch=0,
        step=0,
        fmt="pt",
        topology={"world_size": 1, "parallel_strategy": "none"},
        transform_signature="ab" * 32,
        manifest=stub_manifest(),
    )
    assert meta["transform_signature"] == "ab" * 32


def test_every_training_checkpoint_save_stamps_the_signature() -> None:
    """A save that omits the stamp writes a checkpoint strict parity can never accept."""
    import ast

    from tests.fixtures.loop_source import family_source

    calls = [
        node
        for node in ast.walk(ast.parse(family_source()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"save_step", "save_best"}
    ]
    assert calls, "training_loop no longer saves checkpoints through checkpoint_service"
    unstamped = [
        node.lineno
        for node in calls
        if "transform_signature" not in {kw.arg for kw in node.keywords}
    ]
    assert not unstamped, f"save calls at lines {unstamped} omit transform_signature"
