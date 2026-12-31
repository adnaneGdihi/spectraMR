"""Domain-routing regression tests for ConcreteVirtualFiducialStrategy.

Guards the fix where ``losses.complex_losses`` were silently fed magnitude
tensors, zeroing phase supervision for the phase-physics VF arms (B0 / B1 /
phase-navigator) whose primary metric is ``val_phase_mse``.

These exercise the pure static router ``_apply_domain_losses`` directly so we
avoid the heavyweight BaseTrainingStrategy DI/AMP init chain (same convention
as ``tests/unit/infrastructure/training/test_vf_strategy_val_metrics.py``).
"""

from __future__ import annotations

import contextlib
import pathlib

import torch
import torch.nn as nn

from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
    ConcreteVirtualFiducialStrategy,
)


class _SpyLoss(nn.Module):
    """Records whether the prediction tensor it received was complex."""

    def __init__(self) -> None:
        super().__init__()
        self.saw_complex: bool | None = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.saw_complex = bool(torch.is_complex(pred))
        if torch.is_complex(pred):
            diff = pred - target
            return (diff.real**2 + diff.imag**2).mean()
        return ((pred - target) ** 2).mean()


def _complex_pair(phase_shift: float = 0.0):
    """Two complex tensors with IDENTICAL magnitude, differing only in phase."""
    mag = torch.rand(2, 1, 8, 8) + 0.5
    target = mag.to(torch.complex64)  # phase 0
    pred = (mag * torch.exp(torch.tensor(1j * phase_shift))).to(torch.complex64)
    return pred, target


def test_complex_loss_receives_complex_tensor():
    spy = _SpyLoss()
    pred, target = _complex_pair()
    ConcreteVirtualFiducialStrategy._apply_domain_losses(
        [("spy", spy, 1.0, "complex")], pred, target, torch.device("cpu")
    )
    assert spy.saw_complex is True


def test_image_loss_receives_magnitude_tensor():
    spy = _SpyLoss()
    pred, target = _complex_pair()
    ConcreteVirtualFiducialStrategy._apply_domain_losses(
        [("spy", spy, 1.0, "image")], pred, target, torch.device("cpu")
    )
    assert spy.saw_complex is False


def test_kspace_loss_receives_complex_kspace():
    spy = _SpyLoss()
    pred, target = _complex_pair()
    ConcreteVirtualFiducialStrategy._apply_domain_losses(
        [("spy", spy, 1.0, "kspace")], pred, target, torch.device("cpu")
    )
    assert spy.saw_complex is True


def test_phase_only_difference_supervised_by_complex_not_image():
    """The regression: a pure phase shift is invisible to the magnitude loss
    but caught by the complex loss. The old all-magnitude path missed it."""
    pred, target = _complex_pair(phase_shift=0.5)

    img_total, _ = ConcreteVirtualFiducialStrategy._apply_domain_losses(
        [("spy", _SpyLoss(), 1.0, "image")], pred, target, torch.device("cpu")
    )
    cplx_total, _ = ConcreteVirtualFiducialStrategy._apply_domain_losses(
        [("spy", _SpyLoss(), 1.0, "complex")], pred, target, torch.device("cpu")
    )

    assert img_total.item() < 1e-6, "magnitude loss should be blind to phase"
    assert cplx_total.item() > 1e-3, "complex loss must penalize phase error"


def test_weights_and_loss_dict_keys():
    spy_a, spy_b = _SpyLoss(), _SpyLoss()
    pred, target = _complex_pair(phase_shift=0.3)
    total, loss_dict = ConcreteVirtualFiducialStrategy._apply_domain_losses(
        [("a", spy_a, 2.0, "complex"), ("b", spy_b, 0.5, "image")],
        pred,
        target,
        torch.device("cpu"),
    )
    assert "loss_a" in loss_dict and "loss_b" in loss_dict
    expected = 2.0 * loss_dict["loss_a"] + 0.5 * loss_dict["loss_b"]
    assert torch.allclose(total, expected)


# ── deformation-field routing (m5/m9 hyperelastic-Jacobian) ───────────────────


class _DeformSpyLoss(nn.Module):
    """A loss (like HyperelasticJacobianLoss) that regularises the deformation
    field passed via ``intermediate_outputs`` — not the prediction image."""

    def __init__(self) -> None:
        super().__init__()
        self.saw_field: torch.Tensor | None = None

    def forward(self, pred, target=None, intermediate_outputs=None):
        if intermediate_outputs:
            self.saw_field = intermediate_outputs[0]
            return intermediate_outputs[0].abs().mean()
        return pred.abs().mean()


def test_intermediate_outputs_routed_to_deformation_loss():
    """A loss whose signature accepts intermediate_outputs must receive the
    deformation field — so the incompressibility constraint acts on the VELOCITY
    field, not the reconstructed image (m5/m9 regression)."""
    spy = _DeformSpyLoss()
    pred, target = _complex_pair()
    field = torch.randn(2, 2, 8, 8)
    ConcreteVirtualFiducialStrategy._apply_domain_losses(
        [("hyperelastic_jacobian", spy, 1.0, "image")],
        pred,
        target,
        torch.device("cpu"),
        intermediate_outputs=[field],
    )
    assert spy.saw_field is not None, "deformation field was not routed to the loss"
    assert torch.equal(spy.saw_field, field)


def test_intermediate_outputs_not_passed_to_plain_loss():
    """A plain loss whose signature does NOT accept intermediate_outputs must not
    receive it (no TypeError) — the routing is signature-gated."""
    spy = _SpyLoss()  # forward(pred, target) only
    pred, target = _complex_pair()
    field = torch.randn(2, 2, 8, 8)
    total, _ = ConcreteVirtualFiducialStrategy._apply_domain_losses(
        [("l1", spy, 1.0, "image")],
        pred,
        target,
        torch.device("cpu"),
        intermediate_outputs=[field],
    )
    assert spy.saw_complex is False  # ran normally, no crash


# ---------------------------------------------------------------------------
# Adaptive-conditioning wiring (2026-05-26). Static/pure helpers + the
# optimizer-registration instance method are exercised via a fake ``self`` to
# avoid the heavyweight BaseTrainingStrategy DI/AMP init (same convention as
# the domain-loss router tests above).
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402

from spectramr.config.schemas.conditioning import ConditioningConfig  # noqa: E402
from spectramr.models.conditioning import (  # noqa: E402
    AdaptiveConditioner,
    ConditioningContext,
)

_VF = ConcreteVirtualFiducialStrategy


def _fake_sim(**kw):
    base = dict(
        _motion_severity=2.0,
        b0_strength=0.3,
        enable_b0=True,
        b1_strength=0.2,
        enable_b1=True,
        snr_range=(10.0, 25.0),
        acceleration=4.0,
        enable_undersampling=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_severity_vector_shape_and_values():
    vec = _VF._severity_vector(_fake_sim(), batch_size=3, device=torch.device("cpu"))
    assert vec.shape == (3, 5)
    assert vec[0, 0].item() == pytest.approx(2.0)  # motion_severity
    assert vec[0, 1].item() == pytest.approx(0.3)  # b0
    assert vec[0, 2].item() == pytest.approx(0.2)  # b1


def test_severity_vector_zeros_disabled_fields():
    vec = _VF._severity_vector(_fake_sim(enable_b0=False, enable_b1=False), 1, torch.device("cpu"))
    assert vec[0, 1].item() == 0.0 and vec[0, 2].item() == 0.0


def test_build_context_populates_severity():
    ctx = _VF._build_conditioning_context(["severity_vec"], _fake_sim(), 2, torch.device("cpu"))
    assert isinstance(ctx, ConditioningContext) and ctx.has("severity_vec")


def test_build_context_none_when_no_sources():
    assert _VF._build_conditioning_context([], _fake_sim(), 2, torch.device("cpu")) is None


def test_build_context_rejects_unsupported_source():
    with pytest.raises(ValueError, match="diffusion_t"):
        _VF._build_conditioning_context(["diffusion_t"], _fake_sim(), 2, torch.device("cpu"))


def test_ensure_conditioner_registers_params_with_optimizer():
    cfg = ConditioningConfig(enabled=True, sources=["severity_vec"], embed_dim=8)
    dummy = nn.Linear(2, 2)
    opt = torch.optim.Adam(dummy.parameters(), lr=1e-3)
    fake = SimpleNamespace(
        config=SimpleNamespace(model=SimpleNamespace(conditioning=cfg)),
        env=SimpleNamespace(opt_g=opt),
        device=torch.device("cpu"),
        _conditioner=None,
    )
    cond = _VF._ensure_conditioner(fake, n_channels=2)
    assert cond is not None
    assert len(opt.param_groups) == 2  # conditioner params registered for training


def test_ensure_conditioner_disabled_returns_none():
    fake = SimpleNamespace(
        config=SimpleNamespace(model=SimpleNamespace(conditioning=ConditioningConfig())),
        env=SimpleNamespace(opt_g=None),
        device=torch.device("cpu"),
        _conditioner=None,
    )
    assert _VF._ensure_conditioner(fake, 2) is None


def test_conditioner_film_on_input_is_identity_at_init():
    cfg = ConditioningConfig(enabled=True, sources=["severity_vec"], embed_dim=8)
    cond = AdaptiveConditioner.from_config(cfg, num_features=2)
    ctx = _VF._build_conditioning_context(["severity_vec"], _fake_sim(), 2, torch.device("cpu"))
    x = torch.randn(2, 2, 8, 8)
    assert torch.allclose(cond(x, ctx), x, atol=1e-6)


# ---------------------------------------------------------------------------
# F1 (smoke_audit_20260526): validation_step rendered the k-space prediction
# as the "fake" image without an IFFT, so every ``output_domain: kspace`` VF
# arm produced a 4-corner-blob / concentric-ring artifact (|k-space| shown as
# an image) and a cross-domain ``val_psnr``. The fix routes the prediction
# through ``_to_image_domain`` keyed on the authoritative ``infer_output_domain``,
# symmetric to the target IFFT already present in ``validation_step``.
# ---------------------------------------------------------------------------

from spectramr.infrastructure.physics.fft_ops import fft2c  # noqa: E402


def test_kspace_prediction_is_ifft_to_image_before_visual():
    """A k-space prediction must be IFFT'd to image domain for the visual.

    Regression: builds k-space whose IFFT is a single bright centre pixel; the
    helper must recover that image, NOT pass the raw k-space through.
    """
    device = torch.device("cpu")
    image = torch.zeros(1, 1, 16, 16, dtype=torch.complex64)
    image[0, 0, 8, 8] = 1.0
    ksp = fft2c(image)

    out = _VF._to_image_domain(ksp, "kspace", device)

    assert torch.allclose(out, image, atol=1e-5), "k-space pred must be IFFT'd to image"
    # The bug rendered |k-space| directly — guard against that exact regression.
    assert not torch.allclose(out.abs(), ksp.abs(), atol=1e-3)


def test_image_prediction_passes_through_unchanged():
    """An image-domain prediction must NOT be transformed (no double-IFFT)."""
    device = torch.device("cpu")
    image = torch.rand(1, 1, 16, 16, dtype=torch.complex64)
    out = _VF._to_image_domain(image, "image", device)
    assert torch.allclose(out, image)


# ── 2026-06-02: measurement (mask) is threaded into the DC-bearing model ──


def test_forward_model_threads_undersampling_mask() -> None:
    """_forward_model must add the twin's sampling mask to physics_kwargs."""
    import inspect

    from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
        ConcreteVirtualFiducialStrategy,
    )

    src = inspect.getsource(ConcreteVirtualFiducialStrategy._forward_model)
    assert "undersampling_mask_kwargs(self.simulator)" in src


# ── VF marker routing to marker_signal models (VF review 2026-06-04) ──────────
# virtual_fiducial_strategy._forward_model used to route the marker only to
# generators with a cross_attention/bridge attribute; NeuralAdvectionGenerator
# and DynamicMRNeRF take a per-sample `marker_signal` vector but expose neither,
# so the marker was silently DROPPED and the VF mechanism was inert (m5m9/m10
# produced time-invariant / identity output). These pin the detection seam, the
# scalar derivation, and the end-to-end routing.

_VFS = ConcreteVirtualFiducialStrategy


class _MarkerSignalModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen_marker_signal = None

    def forward(self, x, marker_signal, **kwargs):
        self.seen_marker_signal = marker_signal
        return x  # echo real-stacked tensor


class _XAttnModel(nn.Module):
    cross_attention = True

    def __init__(self) -> None:
        super().__init__()
        self.seen_residual = None

    def forward(self, x, marker_residual, **kwargs):
        self.seen_residual = marker_residual
        return x


class _PlainModel(nn.Module):
    def forward(self, x, **kwargs):
        return x


def test_forward_accepts_marker_signal_detection() -> None:
    assert _VFS._forward_accepts_marker_signal(_MarkerSignalModel()) is True
    assert _VFS._forward_accepts_marker_signal(_XAttnModel()) is False
    assert _VFS._forward_accepts_marker_signal(_PlainModel()) is False


def test_marker_signal_from_residual_is_per_sample_scalar() -> None:
    res = torch.randn(3, 2, 8, 8, dtype=torch.complex64)
    sig = _VFS._marker_signal_from_residual(res)
    assert sig.shape == (3, 1)
    assert torch.isfinite(sig).all()
    assert (sig >= 0).all()  # mean magnitude is non-negative
    # Larger-magnitude residual ⇒ larger signal (it tracks corruption strength).
    big = _VFS._marker_signal_from_residual(res * 5.0)
    assert (big > sig - 1e-6).all()


def _bare_vfs(generator) -> ConcreteVirtualFiducialStrategy:
    s = ConcreteVirtualFiducialStrategy.__new__(ConcreteVirtualFiducialStrategy)
    s.env = SimpleNamespace(generator=generator)
    s._conditioning_context = None
    s._ensure_conditioner = lambda n: None  # skip FiLM conditioner
    s.simulator = SimpleNamespace(last_undersampling_mask=None)  # → no mask kwarg
    return s


def test_forward_model_routes_marker_signal_to_neural_advection_like_model() -> None:
    gen = _MarkerSignalModel()
    strat = _bare_vfs(gen)
    b = 2
    corrupted = torch.randn(b, 1, 8, 8, dtype=torch.complex64)
    marker_res = torch.randn(b, 1, 8, 8, dtype=torch.complex64)
    strat._forward_model(corrupted, marker_res)
    assert gen.seen_marker_signal is not None, "marker_signal was dropped (the bug)"
    assert gen.seen_marker_signal.shape == (b, 1)


def test_forward_model_still_routes_residual_to_cross_attention_model() -> None:
    gen = _XAttnModel()
    strat = _bare_vfs(gen)
    b = 2
    corrupted = torch.randn(b, 1, 8, 8, dtype=torch.complex64)
    marker_res = torch.randn(b, 1, 8, 8, dtype=torch.complex64)
    strat._forward_model(corrupted, marker_res)
    assert gen.seen_residual is not None  # cross-attention path unchanged
    assert gen.seen_residual.shape[1] == 2  # 2-channel real-stacked marker image


# ── 2026-06-07: twin-output debug snapshot (marker-firing visibility) ─────────
# The base "first_steps" snapshot captures the PRE-twin input, so input_raw ==
# input_prepared == target and it cannot confirm the DigitalTwinSimulator fired
# (pitfall #16 facade risk). `_snapshot_twin_outputs` captures the twin OUTPUTS
# and stamps a marker_mechanism_fired flag. These pin the capture contract.


def _twin_snapshot_self(tmp_path, max_calls: int = 8):
    """A bare VFS wired to the REAL ``save_debug_snapshot``, writing under tmp_path.

    Deliberately NOT a spy. The previous version of this helper replaced
    ``self.save_debug_snapshot`` with a recorder, which made every assertion
    below a statement about the arguments rather than about the artifact -- and
    the arguments are exactly where #1188 hides: ``extra`` is now a zero-arg
    callable, so a spy sees a function object where a reader sees the values
    only after the writer resolves it. A recorder goes green on a ``vf_twin``
    snapshot that never reached disk.

    It also configured ``logging.debug_snapshot_max_calls``, retired by RENAMES
    to ``logging.snapshots.max_calls`` -- so it set nothing, and the budget it
    named was never the budget under test. The real schema stub raises on an
    unknown leaf instead.
    """
    from tests.utils.block_config_stub import LoggingConfigStub

    s = ConcreteVirtualFiducialStrategy.__new__(ConcreteVirtualFiducialStrategy)
    s.env = SimpleNamespace(run_output_dir=str(tmp_path))
    s.config = SimpleNamespace(
        training=SimpleNamespace(output_dir=str(tmp_path)),
        logging=LoggingConfigStub(snapshots={"max_calls": max_calls}),
        data=None,
    )
    from spectramr.infrastructure.training.snapshot.policy import ViewPolicy

    s._snapshot_view_policy = ViewPolicy()
    return s


def _twin_traced(s, **kwargs):
    """Run ``_snapshot_twin_outputs`` inside a snapshot step; return its stage and resolved extra."""
    from spectramr.core import snapshot_trace as st
    from spectramr.infrastructure.training.snapshot.stats import resolve_deferred_extra

    trace = st.SnapshotTrace(phase="train", step=kwargs["step"])
    with st.active(trace):
        s._snapshot_twin_outputs(**kwargs)
    (stage,) = [x for x in trace.stages if x.name == "vf_twin"]
    return stage, resolve_deferred_extra(dict(trace.extra))["strategy/vf_twin.extra"]


class _SyncCountingTensor:
    """A ``marker_residual`` stand-in counting the device sync it would cost.

    ``.detach()`` is the first hop of ``float(t.detach().abs().max().item())``,
    so one call here stands for one device->host sync -- the thing
    non-negotiable 9 forbids in the training loop.
    """

    def __init__(self, real: torch.Tensor) -> None:
        self._real = real
        self.syncs = 0

    def detach(self) -> torch.Tensor:
        self.syncs += 1
        return self._real

    def __getattr__(self, name: str):
        return getattr(self._real, name)


def _cplx(*shape):
    return torch.rand(*shape, dtype=torch.complex64)


def test_twin_snapshot_captures_outputs_and_flags_firing(tmp_path) -> None:
    s = _twin_snapshot_self(tmp_path)
    marker_res = _cplx(2, 1, 8, 8) + 0.1  # non-zero ⇒ mechanism fired
    stage, extra = _twin_traced(
        s,
        step=1,
        epoch=0,
        clean_norm=_cplx(2, 1, 8, 8),
        corrupted_norm=_cplx(2, 1, 8, 8),
        marker_residual=marker_res,
        marker_prior_norm=_cplx(2, 1, 8, 8),
    )
    assert set(stage.tensors) == {
        "twin_target_clean",
        "twin_corrupted_input",
        "twin_marker_residual",
        "twin_marker_prior",
    }
    assert extra["marker_mechanism_fired"] is True
    assert extra["marker_residual_abs_max"] > 0.0


def test_twin_snapshot_flags_inert_marker_when_residual_zero(tmp_path) -> None:
    """A zero marker residual (inert mechanism) must be flagged, not hidden."""
    s = _twin_snapshot_self(tmp_path)
    _, extra = _twin_traced(
        s,
        step=1,
        epoch=0,
        clean_norm=torch.zeros(1, 1, 4, 4, dtype=torch.complex64),
        corrupted_norm=torch.zeros(1, 1, 4, 4, dtype=torch.complex64),
        marker_residual=torch.zeros(1, 1, 4, 4, dtype=torch.complex64),
        marker_prior_norm=torch.zeros(1, 1, 4, 4, dtype=torch.complex64),
    )
    assert extra["marker_mechanism_fired"] is False
    assert extra["marker_residual_abs_max"] == 0.0


def test_the_marker_reduction_is_never_paid_on_a_suppressed_step(tmp_path) -> None:
    """#1188: the twin's ``.item()`` must not touch the warm training loop.

    ``_snapshot_twin_outputs`` runs on EVERY training step; only a step the snapshot
    schedule selected has an active trace, and only there may the reduction run.
    """
    s = _twin_snapshot_self(tmp_path)
    zeros = torch.zeros(1, 1, 4, 4, dtype=torch.complex64)
    probes = []
    for step in (1, 2, 3):
        probe = _SyncCountingTensor(zeros + 0.1)
        probes.append(probe)
        s._snapshot_twin_outputs(
            step=step,
            epoch=0,
            clean_norm=zeros,
            corrupted_norm=zeros,
            marker_residual=probe,
            marker_prior_norm=zeros,
        )
    assert [p.syncs for p in probes] == [0, 0, 0]


def test_the_twin_docstring_does_not_claim_a_gate_it_does_not_own() -> None:
    """The docstring is half of what #1188 reports, so it is pinned too.

    It used to say the reduction was "gated to the first
    ``debug_snapshot_max_calls`` steps" -- naming a config key retired by
    RENAMES, and a STEP gate that never existed (``max_calls`` counts calls). A
    reader checking non-negotiable 9 against that sentence would have concluded
    the sync was already handled and moved on, which is what happened.
    """
    import inspect

    doc = inspect.getdoc(ConcreteVirtualFiducialStrategy._snapshot_twin_outputs) or ""
    assert "DEFERRED" in doc
    assert "debug_snapshot_max_calls" not in doc


# `test_twin_snapshot_skipped_past_call_cap` lived here and was red on `dev` (#826).
# Removed rather than repaired, because it asserted a budget this unit no longer owns
# and, as written, could not have passed against any implementation:
#
#   * #706 moved the allowance into `save_debug_snapshot`, keyed per (run_dir, TAG),
#     so `_snapshot_twin_outputs` deliberately keeps "No private budget here" (see its
#     docstring). The test stubbed `save_debug_snapshot` with a spy that has no budget
#     logic -- i.e. it replaced the enforcer, then asserted enforcement.
#   * It also conflated `step=9` with a CALL count: one call is call #1, under any cap.
#   * Its stub set `logging.debug_snapshot_max_calls`, retired by RENAMES to
#     `logging.snapshots.max_calls`, so it configured nothing regardless.
#
# No coverage is lost. The real seam is asserted where the budget actually lives:
# `tests/unit/infrastructure/training/test_debug_snapshot.py::test_max_calls_enforced`
# and `::test_each_tag_gets_its_own_budget` -- the latter being exactly #706's per-tag
# keying. The tests above still pin what this unit DOES own: that it publishes under
# the `vf_twin` tag with the `marker_mechanism_fired` / `marker_residual_abs_max`
# stamps.


# ── 2026-06-07: field self-consistency scoring (qMRI-claim test) ──────────────
# The DigitalTwinSimulator now exposes the B0 geometric-distortion field it
# applies; field-tracking models expose their shift estimate; the VF strategy
# scores them so the headline qMRI claim is actually tested (not image-recon
# only). These pin the seam end-to-end without the heavyweight training stack.

from spectramr.infrastructure.physics.digital_twin.image_geometry import (  # noqa: E402
    simulate_b0_geometric_distortion,
)


def test_twin_b0_distortion_exposes_field_when_requested():
    img = torch.randn(2, 1, 64, 64, dtype=torch.complex64)
    # default return is unchanged (single complex tensor) — no caller breakage.
    assert torch.is_complex(simulate_b0_geometric_distortion(img, (64, 64)))
    out = simulate_b0_geometric_distortion(
        img, (64, 64), b0_strength=0.3, return_field=True, sequence="epi"
    )
    assert isinstance(out, tuple) and len(out) == 3
    dist, b0_map, pe_shift = out
    assert torch.is_complex(dist) and dist.shape == img.shape
    assert b0_map.shape == (2, 64, 64) and pe_shift.shape == (2, 64, 64)
    # EPI: the PE shift is 8x the FE shift, so the tracker has a displacement to recover.
    assert pe_shift.abs().mean() > 0


def _vf_with_field(twin_pe_shift, est):
    s = _VFS.__new__(_VFS)
    s.simulator = SimpleNamespace(last_pe_shift_field=twin_pe_shift)
    s.env = SimpleNamespace(generator=SimpleNamespace(last_shift_estimate=est))
    return s


def test_score_field_zero_when_estimate_matches_twin():
    _, _, pe = simulate_b0_geometric_distortion(
        torch.randn(3, 1, 64, 64, dtype=torch.complex64), (64, 64), return_field=True,
        sequence="epi",  # the tracker scores the EPI phase-encode shift
    )
    twin_char = pe.abs().flatten(1).mean(dim=1)
    est = twin_char / (64 / 2.0)  # invert px→normalised so the model "matches"
    m = _VFS._score_field(_vf_with_field(pe, est))
    assert m["val_field_shift_mae"] < 1e-3
    assert abs(m["val_field_shift_bias"]) < 1e-3
    assert m["val_twin_pe_shift_px"] > 0


def test_score_field_penalises_wrong_estimate():
    _, _, pe = simulate_b0_geometric_distortion(
        torch.randn(3, 1, 64, 64, dtype=torch.complex64), (64, 64), return_field=True,
        sequence="epi",  # the tracker scores the EPI phase-encode shift
    )
    twin_char = pe.abs().flatten(1).mean(dim=1)
    bad = (twin_char * 5.0) / (64 / 2.0)  # 5× too large
    m = _VFS._score_field(_vf_with_field(pe, bad))
    assert m["val_field_shift_mae"] > m["val_twin_pe_shift_px"]  # error exceeds the truth scale


def test_score_field_noop_for_non_field_arms():
    # No twin field (non-EPI arm) → empty, so val_psnr-only arms are unaffected.
    assert _VFS._score_field(_vf_with_field(None, torch.tensor([0.1]))) == {}
    assert _VFS._score_field(_vf_with_field(torch.zeros(1, 1, 8, 8), None)) == {}


# ── real-reference seam (B0 from real data, not a random sim) ─────────────────


def test_score_field_flags_real_vs_self_consistency():
    """val_field_reference_real distinguishes real-reference grading (the twin
    applied a REAL B0 map) from self-consistency on a synthetic field."""
    pe = torch.full((4, 8, 8), 3.0)
    est = torch.tensor([0.05, 0.05, 0.05, 0.05])
    real = _VFS._score_field(_vf_with_field(pe, est), real_reference=True)
    assert real["val_field_reference_real"] == 1.0
    assert "val_field_shift_mae" in real
    selfc = _VFS._score_field(_vf_with_field(pe, est), real_reference=False)
    assert selfc["val_field_reference_real"] == 0.0


def test_slice_field_reduces_5d_volume_and_passes_none():
    assert _VFS._slice_field(None) is None
    assert tuple(_VFS._slice_field(torch.zeros(1, 1, 4, 4, 6)).shape) == (1, 1, 4, 4)
    assert tuple(_VFS._slice_field(torch.zeros(1, 1, 4, 4)).shape) == (1, 1, 4, 4)


# ── phase-path arms: grade a field estimate vs a real B0's structure ──────────


def _vf_phase(b0_field, field_est):
    s = _VFS.__new__(_VFS)
    s.simulator = SimpleNamespace(last_pe_shift_field=None, last_b0_field=b0_field)
    s.env = SimpleNamespace(
        generator=SimpleNamespace(last_shift_estimate=None, last_field_estimate=field_est)
    )
    return s


def test_score_field_structure_grades_real_b0_structure():
    ref = torch.randn(2, 1, 16, 16)
    out = _VFS._score_field(_vf_phase(ref, ref.clone() * 3.0), real_reference=True)
    assert out["val_field_reference_real"] == 1.0
    assert out["val_field_b0_corr"] > 0.99  # identical structure (scale-invariant)
    assert out["val_field_b0_nrmse"] < 1e-3  # scale-fit removes the 3x


def test_score_field_structure_noop_without_real_reference_or_estimate():
    ref = torch.randn(1, 1, 8, 8)
    assert _VFS._score_field(_vf_phase(ref, ref), real_reference=False) == {}
    assert _VFS._score_field(_vf_phase(ref, None), real_reference=True) == {}


def test_phase_models_expose_last_field_estimate():
    from spectramr.models.generators.vf_field_generators import (
        GraphCutUnwrapGenerator,
        PhaseTrackingLSTM,
    )

    x = torch.randn(1, 2, 64, 64)
    for cls in (PhaseTrackingLSTM, GraphCutUnwrapGenerator):
        m = cls(in_channels=2, out_channels=2)
        m(x)
        assert getattr(m, "last_field_estimate", None) is not None
        assert m.last_field_estimate.shape[-2:] == (64, 64)


def test_the_twin_snapshot_is_emitted_unconditionally() -> None:
    """The snapshot schedule alone decides when ``vf_twin`` is recorded.

    Put the call behind ``if self.config...:`` and a snapshot step with that branch
    false records no twin stage, with nothing saying why.

    The sibling test above calls ``_snapshot_twin_outputs`` directly, so it pins
    the tag but would stay green through exactly that regression. Asserting the
    call is a direct statement of the method body is what closes it — a call
    nested in any ``if``/``try``/``for`` is not a child of ``fn.body`` (AST, not
    a call-site regex, because indentation-matching is what gets this wrong).
    """
    import ast
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(ConcreteVirtualFiducialStrategy._step_inputs))
    fn = ast.parse(src).body[0]
    assert isinstance(fn, ast.FunctionDef)

    def _is_twin_call(node: ast.stmt) -> bool:
        return (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "_snapshot_twin_outputs"
        )

    assert any(_is_twin_call(stmt) for stmt in fn.body), (
        "_snapshot_twin_outputs is no longer a direct statement of "
        "_compute_losses_impl. VF's model-input contract is satisfied by that "
        "call alone, so guarding it makes the wrapper raise mid-run. Either "
        "restore the unconditional call or switch VF to _declare_model_input."
    )


# ── 2026-09-03 (VF review): out-of-distribution acceleration readout ─────────
# ``physics.digital_twin.ood_acceleration_range`` used to be the unread
# ``undersampling.out_of_distribution_range`` (58 arms, dropped-key baseline).
# ``_score_at_current_twin`` is the one corrupt-reconstruct-score pass; the
# readout holds the REAL twin at each rung and re-keys what the pass returns.


def _ood_vfs(rng):
    """A bare VFS on a real twin (4x in distribution) with an identity generator."""
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    class _Probe(ConcreteVirtualFiducialStrategy):
        validation_metrics_computer = None  # the base property needs a validation block

    s = _Probe.__new__(_Probe)
    s.env = SimpleNamespace(generator=_PlainModel())
    s._conditioning_context = None
    s._ensure_conditioner = lambda n: None
    s.device = torch.device("cpu")
    s.simulator = DigitalTwinSimulator(
        im_size=(32, 32),
        enable_motion=False,
        snr_range=(100.0, 100.0),
        enable_undersampling=True,
        acceleration=4.0,
        mask_axis="phase",
        phase_encode_axis=-2,
    )
    s.config = SimpleNamespace(
        model=SimpleNamespace(conditioning=ConditioningConfig(), target_domain="image"),
        physics=SimpleNamespace(
            digital_twin=SimpleNamespace(ood_acceleration_range=rng, enable_undersampling=True)
        ),
    )
    return s


def test_ood_readout_scores_every_rung_on_the_real_twin_and_restores_it() -> None:
    from spectramr.infrastructure.training.strategies.ood_acceleration_readout import (
        ood_acceleration_readout,
        ood_accelerations,
    )

    strat = _ood_vfs([8.0, 16.0])  # 32 lines cap the twin at 16x
    target = torch.complex(torch.randn(2, 1, 32, 32), torch.randn(2, 1, 32, 32))
    with torch.no_grad():
        scored = strat._score_at_current_twin(target, None, cache_visuals=True)
        out = ood_acceleration_readout(
            strat.simulator,
            ood_accelerations(strat.config),
            lambda: strat._score_at_current_twin(target, None, cache_visuals=False),
        )
    assert set(scored) == {"val_psnr"} and torch.isfinite(torch.tensor(scored["val_psnr"]))
    assert strat._last_visual_pred is not None  # the in-distribution pass caches visuals
    assert set(out) == {"val_ood_8x_psnr", "val_ood_16x_psnr", "val_ood_accelerations"}
    assert out["val_ood_accelerations"] == 2.0
    assert all(torch.isfinite(torch.tensor(v)) for v in out.values())
    assert strat.simulator.acceleration == 4.0 and strat.simulator.enable_undersampling is True


def test_no_declared_range_gives_a_zero_count_and_no_extra_pass() -> None:
    from spectramr.infrastructure.training.strategies.ood_acceleration_readout import (
        ood_acceleration_readout,
        ood_accelerations,
    )

    strat = _ood_vfs(None)
    out = ood_acceleration_readout(
        strat.simulator, ood_accelerations(strat.config), lambda: pytest.fail("no rung, no pass")
    )
    assert out == {"val_ood_accelerations": 0.0}


def test_validation_step_scores_the_field_before_the_ood_rungs() -> None:
    """The field self-consistency reads the twin's LAST fields: it must run before the rungs."""
    import inspect

    src = inspect.getsource(ConcreteVirtualFiducialStrategy._validation_step_body)
    assert src.index("self._score_field(") < src.index("ood_acceleration_readout(")


def test_vf_strategy_reads_the_range_and_does_not_claim_the_undersampling_block() -> None:
    """The twin owns the acceleration; the top-level block reaches nothing here."""
    assert ConcreteVirtualFiducialStrategy.reads_ood_acceleration_range is True
    assert ConcreteVirtualFiducialStrategy.applies_undersampling is False
    assert "applies_undersampling" not in ConcreteVirtualFiducialStrategy.__dict__


def test_severity_vector_reports_the_rate_the_twin_is_held_at() -> None:
    """The conditioning context is rebuilt per pass, so a severity-conditioned model is
    told the OOD rate inside ``at_acceleration`` and the training rate outside it."""
    strat = _ood_vfs([16.0])
    device = torch.device("cpu")
    outside = _VF._severity_vector(strat.simulator, 1, device)[0, -1].item()
    with strat.simulator.at_acceleration(16.0):
        inside = _VF._severity_vector(strat.simulator, 1, device)[0, -1].item()
    assert abs(outside - (4.0 - 1.0) / 15.0) < 1e-6
    assert abs(inside - 1.0) < 1e-6


# ── #867: phase metrics at VF validation see the complex pair ─────────────────
# ``_score_at_current_twin`` scored the metric set on magnitudes, so a declared
# ``phase_mse`` (exp_vf_04) raised PhaseBlindInputError and the strategy's broad
# ``except`` reduced the step to ``val_psnr`` alone.


def _vfs_with_phase_metrics():
    from spectramr.core.metrics.computer import ValidationMetricsComputer
    from spectramr.core.metrics.types import ValidationMetricsConfig

    strat = _ood_vfs([])
    strat.validation_metrics_computer = ValidationMetricsComputer(
        ValidationMetricsConfig.from_dict({"metrics": ["psnr", "phase_mse"]}), device="cpu"
    )
    return strat


def test_phase_metrics_are_scored_on_the_complex_pair() -> None:
    strat = _vfs_with_phase_metrics()
    target = torch.complex(torch.randn(2, 1, 32, 32), torch.randn(2, 1, 32, 32))
    with torch.no_grad():
        scored = strat._score_at_current_twin(target, None, cache_visuals=False)
    assert {"val_psnr", "psnr", "phase_mse"} <= set(scored)
    assert torch.isfinite(torch.tensor(scored["phase_mse"]))


def test_a_phase_blind_metric_set_raises_instead_of_degrading(monkeypatch) -> None:
    """Planted: the pre-fix magnitude-only call must fail loudly, not leave val_psnr alone."""
    from spectramr.core.metrics.complex_input import PhaseBlindInputError
    from spectramr.infrastructure.training.strategies import virtual_fiducial_strategy as vfs
    from spectramr.infrastructure.training.utils.metric_views import MetricViews

    monkeypatch.setattr(vfs, "MetricViews", lambda p, t, *_: MetricViews(p, t))
    strat = _vfs_with_phase_metrics()
    target = torch.complex(torch.randn(2, 1, 32, 32), torch.randn(2, 1, 32, 32))
    with torch.no_grad(), pytest.raises(PhaseBlindInputError):
        strat._score_at_current_twin(target, None, cache_visuals=False)


def test_the_conditioner_is_declared_exactly_when_it_is_built():
    """The audit and the builder share one predicate (#2629): declared as a bare group only
    for a config that builds the conditioner, so VF without conditioning is not refused."""
    on = SimpleNamespace(
        model=SimpleNamespace(
            conditioning=ConditioningConfig(enabled=True, sources=["severity_vec"], embed_dim=8)
        )
    )
    off = SimpleNamespace(model=SimpleNamespace(conditioning=ConditioningConfig()))
    assert ("_conditioner", "param_group") in _VF.owned_module_declarations(on)
    assert _VF.owned_module_declarations(off) == ()


# ── #183: train-side metrics on the views validation scores ────────────────────


def test_train_metrics_score_phase_metrics_on_the_complex_pair_at_the_live_step() -> None:
    """A real computer with phase metrics: magnitudes alone raised PhaseBlindInputError."""
    from types import SimpleNamespace

    from spectramr.core.metrics.computer import create_validation_metrics_computer

    strategy = object.__new__(_VF)
    strategy.config = SimpleNamespace()
    strategy.device = torch.device("cpu")
    strategy.loop_state = SimpleNamespace(iteration=1)  # the first step always scores
    strategy._metric_output_domain = "kspace"
    strategy._training_computer = create_validation_metrics_computer(
        ["psnr", "complex_hfen", "phase_mse"], device="cpu"
    )
    image = torch.zeros(1, 1, 32, 32, dtype=torch.complex64)
    image[0, 0, 8:24, 8:24] = 0.5 + 0.5j
    ksp = fft2c(image)

    out = strategy._train_metrics(ksp, image)
    assert set(out) == {"train_psnr", "train_complex_hfen", "train_phase_mse"}
    assert out["train_complex_hfen"] < 1e-4 and out["train_phase_mse"] < 1e-4

    strategy.loop_state.iteration = 101  # off the default cadence of 100
    assert strategy._train_metrics(ksp, image) == {}


# ── Held-out severity (validation.gates.held_out_severity_grid) ──────────────
# The severity-prompt pair's primary endpoint: the twin's motion/B0/B1 strengths are
# scaled by each multiplier, the prompt is rebuilt from the scaled twin, and the scores
# come back as val_<metric>_heldout_x<k>. Driven from the real arm through the factory.

_VF_ARMS = pathlib.Path(__file__).resolve().parents[5] / "experiments/inprogress/vf"


def _vfs_from_arm(name: str, monkeypatch) -> ConcreteVirtualFiducialStrategy:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    config = TrainingSettings.from_yaml(str(_VF_ARMS / f"{name}.yaml"))
    cls = TrainingStrategyFactory().get_strategy_class(config)
    assert issubclass(cls, ConcreteVirtualFiducialStrategy)
    monkeypatch.setattr(cls, "validation_metrics_computer", None, raising=False)
    s = cls.__new__(cls)
    s.config = config
    s.device = torch.device("cpu")
    s._setup_strategy_specific_components()
    s.env = SimpleNamespace(generator=_PlainModel())
    s._ensure_conditioner = lambda n: None
    s.snapshot_source = lambda *_: contextlib.nullcontext()
    s._capture_model_output = lambda **_: contextlib.nullcontext()
    s._compute_losses_impl = lambda *a, **k: {}
    s._score_field = lambda **_: {}
    return s


def test_the_held_out_pass_scores_the_severity_arm_at_every_multiplier(monkeypatch) -> None:
    from spectramr.infrastructure.training.held_out_pass import HeldOutPass

    s = _vfs_from_arm("exp_vf_severity_prompt_conditioning_v1", monkeypatch)
    sim = s.simulator
    base = (sim._motion_severity, sim.b0_strength, sim.b1_strength)

    prompts: list[torch.Tensor] = []
    real = ConcreteVirtualFiducialStrategy._severity_vector

    def spy(simulator, batch_size, device):
        vec = real(simulator, batch_size, device)
        prompts.append(vec[0, :3].clone())
        return vec

    monkeypatch.setattr(type(s), "_severity_vector", staticmethod(spy))
    target = torch.randn(1, 8, *sim.im_size)
    runner = HeldOutPass.for_strategy(s, torch.device("cpu"))
    assert runner is not None and runner.levels == (1.5, 2.0, 3.0)

    def step():
        return s.validation_step(target, target, batch_idx=0)

    with torch.no_grad():
        id_rng = runner.rng_state()
        ident = step()
        out = runner.run(step, ident, id_rng)

    assert not any("heldout" in k for k in ident)
    for k in ("1.5", "2", "3"):
        assert f"val_psnr_heldout_x{k}" in out
    assert out["val_heldout_severities"] == 3.0
    # In-distribution prompt first, then one per multiplier: the conditioned model is shown
    # the held-out severity it is scored at.
    expected = torch.tensor(base)
    expected[1:] *= torch.tensor([float(sim.enable_b0), float(sim.enable_b1)])
    assert len(prompts) == 4
    for got, scale in zip(prompts, (1.0, 1.5, 2.0, 3.0), strict=True):
        assert torch.allclose(got, expected * scale)
    assert (sim._motion_severity, sim.b0_strength, sim.b1_strength) == base


def test_an_inert_operator_is_refused_on_the_real_severity_arm(monkeypatch) -> None:
    from spectramr.infrastructure.training.held_out_pass import HeldOutIdentityError, HeldOutPass

    s = _vfs_from_arm("exp_vf_severity_prompt_conditioning_v1", monkeypatch)
    monkeypatch.setattr(type(s), "held_out_level", lambda self, kind, level: contextlib.nullcontext())
    target = torch.randn(1, 8, *s.simulator.im_size)
    runner = HeldOutPass.for_strategy(s, torch.device("cpu"))

    def step():
        return s.validation_step(target, target, batch_idx=0)

    with torch.no_grad():
        id_rng = runner.rng_state()
        ident = step()
        runner.run(step, ident, id_rng)
    with pytest.raises(HeldOutIdentityError):
        runner.refuse_inert(runner.counts())


def test_a_held_out_multiplier_inside_the_training_range_is_refused() -> None:
    from spectramr.config.schemas.physics import DigitalTwinConfig
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    gates = SimpleNamespace(
        held_out_severity_eval=True,
        held_out_severity_grid=[0.5],
        held_out_accelerations=None,
        held_out_severity_axes=None,
    )
    config = SimpleNamespace(
        validation=SimpleNamespace(gates=gates),
        physics=SimpleNamespace(digital_twin=DigitalTwinConfig(enabled=True, enable_motion=True)),
    )
    found = held_out_blocker(_VFS, config)
    assert found is not None and "must exceed 1" in found


def test_validation_scores_the_same_batch_identically_and_keeps_the_training_rng() -> None:
    """The twin's draws are pinned per batch: two passes agree, and the caller's RNG is untouched."""
    from spectramr.core.metrics.computer import ValidationMetricsComputer
    from spectramr.core.metrics.types import ValidationMetricsConfig

    strat = _ood_vfs([])
    strat.validation_metrics_computer = ValidationMetricsComputer(
        ValidationMetricsConfig.from_dict({"metrics": ["psnr"]}), device="cpu"
    )
    from spectramr.infrastructure.training.strategies.validation_rng import (
        fixed_validation_draws,
    )

    target = torch.complex(torch.rand(1, 1, 32, 32), torch.rand(1, 1, 32, 32))
    torch.manual_seed(7)
    before = torch.get_rng_state()
    with fixed_validation_draws(torch.device("cpu"), 3):
        first = strat._score_at_current_twin(target, None, cache_visuals=False)
    with fixed_validation_draws(torch.device("cpu"), 3):
        second = strat._score_at_current_twin(target, None, cache_visuals=False)
    assert first["val_psnr"] == second["val_psnr"]
    assert torch.equal(torch.get_rng_state(), before)


def test_the_loss_converts_a_kspace_target_itself_and_says_so() -> None:
    def cfg(dataset_type):
        return SimpleNamespace(data=SimpleNamespace(dataset_type=dataset_type))

    assert ConcreteVirtualFiducialStrategy.converts_loader_target(cfg("kspace"))
    assert not ConcreteVirtualFiducialStrategy.converts_loader_target(cfg("bart_kspace"))

    def image_mode():
        return SimpleNamespace(
            data=SimpleNamespace(
                dataset_type="kspace", coils=SimpleNamespace(processing_mode="rss_image")
            )
        )

    assert not ConcreteVirtualFiducialStrategy.converts_loader_target(image_mode())


def test_validation_grades_the_chained_target_and_chains_it_once() -> None:
    """Where the chain is the only conversion, validation grades what training fits."""
    s = _bare_vfs(_PlainModel())
    s.device = torch.device("cpu")
    s.adapter_chains = {"pre_loss_target": [lambda x: x + 1.0]}
    seen = []
    s._validation_step_body = lambda _i, target, **kw: seen.append((target, kw)) or {}
    raw = torch.zeros(1, 2, 4, 4)

    s.validation_step(raw, raw, batch_idx=0)

    torch.testing.assert_close(seen[0][0], raw + 1.0)
    assert len(seen) == 1


# ── Losses come from LossBuilder (env.losses) and the shared weight resolver ──────────


def test_the_arm_trains_the_builder_instances_at_the_shared_weight(monkeypatch) -> None:
    """``create_loss(name)`` + the raw entry weight skipped kwargs, warm-up and loss_schedule."""
    from spectramr.infrastructure.training.builders.loss_builder import LossBuilder

    s = _vfs_from_arm("experiment_vf_method_b_hyper_mamba_v2", monkeypatch)
    built = LossBuilder(s.config, torch.device("cpu")).build_reconstruction_losses().build()
    s.env.losses = built

    s.loop_state = SimpleNamespace(iteration=0, loss_weight_overrides={})
    # The arm declares ``warmup_losses: []``, so its l1 trains from step 0.
    assert s._weighted_loss_specs() == [("l1", built["l1"], 10.0, "image")]
    s.loop_state = SimpleNamespace(iteration=2000, loss_weight_overrides={})
    assert s._weighted_loss_specs() == [("l1", built["l1"], 10.0, "image")]
    s.loop_state = SimpleNamespace(iteration=2000, loss_weight_overrides={"l1": 2.0})
    assert s._weighted_loss_specs()[0][2] == 2.0


def _losses(output_domain: str = "image", **entry) -> SimpleNamespace:
    from spectramr.config.schemas.loss import LossComponentConfig

    return SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[LossComponentConfig(name="l1", weight=1.0, **entry)],
            kspace_losses=[],
            complex_losses=[],
            policy=SimpleNamespace(output_domain=output_domain),
        )
    )


def test_a_declared_loss_the_builder_did_not_build_raises() -> None:
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
        bind_builder_losses,
    )

    with pytest.raises(ConfigurationError, match=r"\['l1'\] are not in env.losses"):
        bind_builder_losses({"hfen": nn.L1Loss()}, [("l1", "image")], "VF")


@pytest.mark.parametrize(
    ("config", "match"),
    [(_losses("kspace"), "transformed twice"), (_losses(role="source"), "role='source'")],
)
def test_entries_the_builder_would_not_hand_over_bare_are_refused(config, match) -> None:
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
        declared_domain_losses,
    )

    with pytest.raises(ConfigurationError, match=match):
        declared_domain_losses(config, ("kspace", "image", "complex"), "VF")


def test_marker_inputs_reach_the_correction_losses_that_name_them() -> None:
    """``gnl_consistency`` trains on the marker term, and a plain loss never sees the kwargs."""
    import torch

    from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
        ConcreteVirtualFiducialStrategy,
    )
    from spectramr.models.losses.vf_correction_losses import GNLConsistencyLoss

    torch.manual_seed(0)
    pred = torch.randn(2, 1, 8, 8, dtype=torch.complex64)
    target = torch.randn(2, 1, 8, 8, dtype=torch.complex64)
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., 2:4, 2:4] = 1.0
    prior = torch.randn(1, 1, 8, 8, dtype=torch.complex64)
    gnl = GNLConsistencyLoss().train()

    total, parts = ConcreteVirtualFiducialStrategy._apply_domain_losses(
        [("gnl_consistency", gnl, 1.0, "image"), ("l1", torch.nn.L1Loss(), 1.0, "image")],
        pred,
        target,
        torch.device("cpu"),
        marker_inputs={"marker_mask": mask, "marker_prior": prior},
    )

    expected = gnl(pred.abs(), target.abs(), marker_mask=mask, marker_prior=prior.abs())
    torch.testing.assert_close(parts["loss_gnl_consistency"], expected)
    assert torch.isfinite(total)


def test_domain_losses_reach_the_gradient_conflict_recorder(tmp_path) -> None:
    from spectramr.infrastructure.training.gradient_conflict import GradientConflict

    model = nn.Module()
    model.w = nn.Parameter(torch.ones(1))
    mag = torch.rand(2, 1, 8, 8) + 0.5
    pred = (mag * model.w).to(torch.complex64) * torch.exp(torch.tensor(0.3j))
    target = mag.to(torch.complex64)
    rec = GradientConflict(tmp_path, 1)
    with rec.step(0):
        total, _ = ConcreteVirtualFiducialStrategy._apply_domain_losses(
            [("a", _SpyLoss(), 2.0, "complex"), ("b", _SpyLoss(), 0.5, "image")],
            pred,
            target,
            torch.device("cpu"),
        )
        rec.after_closure(name="generator", model=model, loss=total, scaler=None, global_step=0)
    rows = rec.path.read_text().splitlines()
    assert len(rows) == 2 and ",loss_a,loss_b," in rows[1]


class _Twin:
    """The simulator surface ``_compute_losses_impl`` reads: a call and a marker mask."""

    def __init__(self) -> None:
        self.marker_mask = torch.zeros(1, 1, 8, 8)
        self.marker_mask[..., 2:4, 2:4] = 1.0

    def __call__(self, x, external_b0_field=None):
        return x * 0.9, x * self.marker_mask, x


def test_compute_losses_impl_reports_every_term_including_the_marker(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from spectramr.infrastructure.training.gradient_conflict import GradientConflict
    from spectramr.infrastructure.training.loop_state import LoopState
    from spectramr.infrastructure.training.strategies import simulator_builder
    from tests.utils.weight_table_stub import weight_table

    monkeypatch.setattr(simulator_builder, "loss_inverts_kspace_target", lambda config: False)
    gen = nn.Module()
    gen.w = nn.Parameter(torch.ones(1))
    gen.eval()  # validation-mode branch: no train metrics
    st = object.__new__(ConcreteVirtualFiducialStrategy)
    st.__dict__.update(
        config=SimpleNamespace(model=SimpleNamespace(conditioning=SimpleNamespace(sources=[]))),
        device=torch.device("cpu"),
        simulator=_Twin(),
        env=SimpleNamespace(generator=gen),
        _twin_input=lambda x: x,
        _slice_field=lambda f: f,
        _compute_marker_residual=lambda corrupted, prior: corrupted - prior,
        _normalize_to_range=lambda x: (x, torch.tensor(0.0), torch.tensor(1.0)),
        _snapshot_twin_outputs=lambda **_: None,
        _build_conditioning_context=lambda *_: None,
        _forward_model=lambda corrupted, residual, **_: corrupted * gen.w,
        _weighted_loss_specs=lambda: [("l1", _SpyLoss(), 2.0, "image")],
        loss_marker=lambda pred, clean, marker_mask, ideal_marker: (
            ((pred - clean).abs() ** 2) * marker_mask
        ).mean(),
        _lambda_marker=0.5,
        loop_state=LoopState(),
        _loss_weight_table=weight_table({}),
    )
    target = (torch.rand(1, 1, 8, 8) + 0.5).to(torch.complex64)
    rec = GradientConflict(tmp_path, 1)
    with rec.step(0):
        out = st._compute_losses_impl(target, target, 0)
        rec.after_closure(
            name="generator", model=gen, loss=out["g_total_loss"], scaler=None, global_step=0
        )
    [row] = rec.path.read_text().splitlines()[1:]
    assert row.split(",")[2:4] == ["loss_l1", "loss_marker"]


def test_vf_setup_builds_marker_corruption_from_its_list_entry(monkeypatch) -> None:
    """Planted: ``create_loss("marker_corruption")`` with no kwargs drops the entry's lambdas."""
    from types import SimpleNamespace

    from spectramr.config.schemas.loss import LossConfigSchema
    from spectramr.infrastructure.training.strategies import virtual_fiducial_strategy as mod

    monkeypatch.setattr(mod, "build_simulator_from_config", lambda *a, **k: None)
    monkeypatch.setattr(mod, "require_epi_profile", lambda *_: None)
    monkeypatch.setattr(mod, "declared_domain_losses", lambda *a, **k: [("l1", "image")])
    entry = {"name": "marker_corruption", "kwargs": {"lambda_l1": 3.0, "lambda_consistency": 0.4}}
    s = object.__new__(mod.ConcreteVirtualFiducialStrategy)
    s.device = torch.device("cpu")
    s.config = SimpleNamespace(
        losses=LossConfigSchema(image_losses=[entry], policy={"output_domain": "image"}),
        training=SimpleNamespace(),
    )
    s._setup_strategy_specific_components()
    assert (s.loss_marker.lambda_l1, s.loss_marker.lambda_consistency) == (3.0, 0.4)


def test_forward_model_keeps_each_coil_paired_with_itself() -> None:
    """An identity generator returns the coils it was given, whatever their number."""
    strat = _bare_vfs(torch.nn.Identity())
    strat.simulator = SimpleNamespace(last_undersampling_mask=None)  # ty: ignore[invalid-assignment]
    coils = torch.randn(2, 4, 8, 8, dtype=torch.complex64)
    out = strat._forward_model(coils, coils)
    assert torch.equal(out, coils)


def test_a_failing_metric_raises_instead_of_leaving_val_psnr_alone() -> None:
    strat = _vfs_with_phase_metrics()

    def fail(*_a, **_k):
        raise RuntimeError("metric broke")

    strat.validation_metrics_computer = SimpleNamespace(compute=fail)
    target = torch.complex(torch.randn(2, 1, 32, 32), torch.randn(2, 1, 32, 32))
    with torch.no_grad(), pytest.raises(RuntimeError, match="metric broke"):
        strat._score_at_current_twin(target, None, cache_visuals=False)


def test_a_failed_field_score_raises_instead_of_dropping_the_metric() -> None:
    """A swallowed error removed ``val_field_*`` from the report with no visible trace."""
    s = _bare_vfs(SimpleNamespace(last_shift_estimate="not a tensor", last_field_estimate="no"))
    s.simulator = SimpleNamespace(  # ty: ignore[invalid-assignment]
        last_pe_shift_field=torch.zeros(1, 1, 8, 8), last_b0_field=torch.zeros(1, 1, 8, 8)
    )
    with pytest.raises(AttributeError):
        s._score_field()
    s.simulator.last_pe_shift_field = None  # ty: ignore[invalid-assignment]
    with pytest.raises(AttributeError):
        s._score_field(real_reference=True)
    assert s._score_field(real_reference=False) == {}  # nothing to grade is not a failure
