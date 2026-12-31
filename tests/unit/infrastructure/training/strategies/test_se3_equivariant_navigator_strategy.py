"""Unit tests for SE3EquivariantNavigatorStrategy (B-3 of the VF campaign).

The full strategy ``__init__`` builds the DI container + AMP + a NUFFT-backed
KinematicForwardOperator (CUDA-only), so these tests exercise the strategy's
pure, device-agnostic helpers via ``__new__`` (bypassing the heavy base init).
Direct-import per the source<->test pairing rule.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import _to_complex
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.se3_equivariant_navigator_strategy import (
    SE3EquivariantNavigatorStrategy,
)


def _bare_strategy() -> SE3EquivariantNavigatorStrategy:
    """Construct without running BaseTrainingStrategy.__init__ (no DI/CUDA)."""
    s = SE3EquivariantNavigatorStrategy.__new__(SE3EquivariantNavigatorStrategy)
    s.device = torch.device("cpu")
    s.config = None
    return s


def test_to_complex_from_real_interleaved() -> None:
    real = torch.arange(2 * 4 * 3 * 3, dtype=torch.float32).reshape(2, 4, 3, 3)
    cplx = _to_complex(real)
    assert cplx.is_complex()
    assert cplx.shape == (2, 2, 3, 3)
    # interleaved layout: channel 0 -> real of coil 0, channel 1 -> imag of coil 0.
    assert torch.equal(cplx[:, 0].real, real[:, 0])
    assert torch.equal(cplx[:, 0].imag, real[:, 1])


def test_to_complex_passthrough_on_complex() -> None:
    c = torch.randn(2, 2, 4, 4, dtype=torch.complex64)
    assert _to_complex(c) is c


def test_complex_to_real_round_trip() -> None:
    s = _bare_strategy()
    c = torch.randn(2, 3, 5, 5, dtype=torch.complex64)
    real = s._complex_to_real(c)
    assert real.shape == (2, 6, 5, 5)
    back = _to_complex(real)
    assert torch.allclose(back.real, c.real, atol=1e-6)
    assert torch.allclose(back.imag, c.imag, atol=1e-6)


def test_apply_domain_losses_routes_by_domain() -> None:
    """Each loss is evaluated on the tensor domain it was declared under."""
    s = _bare_strategy()

    seen_domains: dict[str, str] = {}

    def make_probe(name: str):
        def probe(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            # complex domain => complex tensor; image => real magnitude.
            seen_domains[name] = "complex" if p.is_complex() else "real"
            return (p.abs() if p.is_complex() else p).mean() - (
                t.abs() if t.is_complex() else t
            ).mean()

        return probe

    specs = [
        ("img_l1", make_probe("img_l1"), 1.0, "image"),
        ("cplx", make_probe("cplx"), 0.5, "complex"),
        ("ksp", make_probe("ksp"), 0.25, "kspace"),
    ]

    pred = torch.randn(2, 2, 8, 8)
    target = torch.randn(2, 2, 8, 8)
    g_total, loss_dict = s._apply_domain_losses(specs, pred, target)

    assert seen_domains["img_l1"] == "real"
    assert seen_domains["cplx"] == "complex"
    assert seen_domains["ksp"] == "complex"  # fft2c output is complex
    assert "loss_img_l1" in loss_dict
    assert "loss_cplx" in loss_dict
    assert "loss_ksp" in loss_dict
    assert torch.is_tensor(g_total)


def test_apply_domain_losses_weighting() -> None:
    s = _bare_strategy()

    def const_loss(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.tensor(2.0)

    specs = [
        ("a", const_loss, 1.0, "image"),
        ("b", const_loss, 3.0, "image"),
    ]
    pred = torch.randn(1, 2, 4, 4)
    target = torch.randn(1, 2, 4, 4)
    g_total, _ = s._apply_domain_losses(specs, pred, target)
    # 1.0*2 + 3.0*2 == 8
    assert float(g_total) == 8.0


def test_strategy_inherits_required_mixins() -> None:
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
    from spectramr.infrastructure.training.strategies.mixins.adversarial import (
        AdversarialMixin,
    )
    from spectramr.infrastructure.training.strategies.mixins.reconstruction import (
        ReconstructionMixin,
    )

    mro = SE3EquivariantNavigatorStrategy.__mro__
    assert BaseTrainingStrategy in mro
    assert ReconstructionMixin in mro
    assert AdversarialMixin in mro


class _LatentGenerator(torch.nn.Module):
    """Latent encoder plus a settable latent-to-latent map (the stack under test)."""

    def __init__(self, stack) -> None:
        super().__init__()
        self.stack = stack
        self.w = torch.nn.Parameter(torch.randn(6, 6, dtype=torch.float64) * 0.3)

    def encode_motion_latent(self, ksp: torch.Tensor) -> torch.Tensor:
        return ksp.flatten(1).reshape(ksp.shape[0], -1, 6)[:, :5] @ self.w

    def refine_motion_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.stack(z)


def _eq_strategy(stack, *, lam: float = 0.0, seed: int = 3, num_rotations: int = 8):
    from spectramr.models.losses.registry import create_loss

    s = _bare_strategy()
    s.loop_state = LoopState()
    s.env = type("E", (), {"generator": _LatentGenerator(stack)})()
    s._eq_defect = create_loss(
        "se3_equivariance_defect", group="SO3", num_rotations=num_rotations, seed=seed
    )
    s._lambda_eq = lam
    s._weighted_loss_specs = lambda: []
    s._apply_domain_losses = lambda specs, p, t: (torch.zeros((), dtype=torch.float64), {})
    ksp = torch.randn(2, 30, dtype=torch.float64)
    s._corrupt_and_forward = lambda tb: (tb, tb, ksp)
    return s


def _rot_equivariant(z: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.vector_norm(z[..., :3], dim=-1, keepdim=True)
    return z * (1.0 + torch.tanh(n))  # norm-gated scaling commutes with Ad_(R,0)


def _component_mix(z: torch.Tensor) -> torch.Tensor:
    return z * torch.tensor([1.0, 2.0, 3.0, 0.5, 1.5, 2.5], dtype=z.dtype)  # breaks rotations


def test_monitor_is_positive_for_a_non_equivariant_stack() -> None:
    out = _eq_strategy(_component_mix)._compute_losses_impl(torch.zeros(1), torch.zeros(1), 0)
    assert float(out["loss_se3_equivariance"]) > 1e-2


def test_monitor_is_zero_for_an_equivariant_stack() -> None:
    out = _eq_strategy(_rot_equivariant)._compute_losses_impl(torch.zeros(1), torch.zeros(1), 0)
    assert float(out["loss_se3_equivariance"]) < 1e-6  # rotations are drawn in float32


def test_monitor_changes_with_seed_and_num_rotations() -> None:
    def val(**kw):
        s = _eq_strategy(_component_mix, **kw)
        return float(s._compute_losses_impl(torch.zeros(1), torch.zeros(1), 0)["loss_se3_equivariance"])

    base = val()
    assert val(seed=4) != base
    assert val(num_rotations=2) != base


def test_weight_zero_is_a_pure_monitor_and_weight_positive_trains_it() -> None:
    off = _eq_strategy(_component_mix, lam=0.0)._compute_losses_impl(torch.zeros(1), torch.zeros(1), 0)
    assert not off["g_total_loss"].requires_grad
    assert float(off["g_total_loss"]) == 0.0
    on_s = _eq_strategy(_component_mix, lam=0.5)
    on = on_s._compute_losses_impl(torch.zeros(1), torch.zeros(1), 0)
    assert float(on["g_total_loss"].detach()) == pytest.approx(0.5 * float(on["loss_se3_equivariance"]))
    on["g_total_loss"].backward()
    assert on_s.env.generator.w.grad is not None


def test_snapshot_context_stamps_the_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from spectramr.infrastructure.training.strategies.base_support import snapshots

    monkeypatch.setattr(snapshots, "_snapshot_context", lambda self: {})
    s = _bare_strategy()
    s._lambda_eq = 0.25
    s._eq_provenance = {"seed": 7, "num_rotations": 8}
    assert s._snapshot_context()["se3_equivariance"] == {"seed": 7, "num_rotations": 8, "lambda": 0.25}


def test_corrupt_and_forward_brings_target_to_image_domain() -> None:
    """F-kspace-real (smoke 2026-06-13): the svd-coil exp_p3 target is delivered
    as k-space; ``_corrupt_and_forward`` must IFFT it to image domain before the
    kinematic op / loss / cached visuals, or the REAL reference renders as raw
    |k-space| and the FAKE collapses to black. Pin the call site + the inherited
    seam's behaviour on a svd config."""
    import pathlib
    from types import SimpleNamespace

    src = pathlib.Path(
        "src/spectramr/infrastructure/training/strategies/se3_equivariant_navigator_strategy.py"
    ).read_text(encoding="utf-8")
    assert "self._ensure_image_domain_target(target_complex)" in src, (
        "_corrupt_and_forward must route the target through the k-space->image seam"
    )

    s = _bare_strategy()
    s.config = SimpleNamespace(
        model=SimpleNamespace(model_type="se3_equivariant_dc_navigator", target_domain="image"),
        data=SimpleNamespace(
            dataset_type="kspace",
            normalize_kspace=True,
            output_domain="image",
            coil_processing_mode="svd",
        ),
        physics=SimpleNamespace(kspace=SimpleNamespace(enable_kspace_recon=False)),
    )
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    kspace = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    assert torch.allclose(s._ensure_image_domain_target(kspace), ifft2c(kspace), atol=1e-6)


def test_se3_loss_rejects_image_accepts_latent_F10() -> None:
    """Pin the loss contract the fix relies on: [B,L,6] latent is valid; a 4D
    image (the exp_p3 crash input) is rejected with a clear shape error."""
    import pytest

    from spectramr.models.losses.se3_equivariance_defect import (
        SE3EquivarianceDefectLoss,
    )

    loss = SE3EquivarianceDefectLoss(group="SO3", num_rotations=2, seed=0)
    out = loss(torch.randn(2, 4, 6))  # [B, L, 6] trajectory latent
    assert out.ndim == 0 and torch.isfinite(out)
    with pytest.raises(ValueError, match=r"\[B, L, 6\]"):
        loss(torch.randn(4, 2, 256, 256))  # the exp_p3 image that crashed


def test_weighted_specs_bind_builder_instances_with_the_shared_weight() -> None:
    """Instances come from env.losses; weights from the shared resolver (warm-up, schedule)."""
    from types import SimpleNamespace

    from spectramr.config.schemas.loss import LossComponentConfig
    from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
        declared_domain_losses,
    )

    s = _bare_strategy()
    s.config = SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[
                LossComponentConfig(name="l1", weight=1.0),
                LossComponentConfig(name="hfen", weight=0.1),
            ],
            kspace_losses=[],
            complex_losses=[],
            policy=SimpleNamespace(output_domain="image"),
        )
    )
    built = {"l1": torch.nn.L1Loss(), "hfen": torch.nn.MSELoss()}
    s.env = SimpleNamespace(losses=built)
    s._loss_entries = declared_domain_losses(s.config, ("kspace", "image", "complex"), "SE3")
    s._bound_losses = None

    s.loop_state = SimpleNamespace(iteration=0, loss_weight_overrides={})
    assert s._weighted_loss_specs() == [
        ("l1", built["l1"], 0.0, "image"),  # l1 is warm-up gated
        ("hfen", built["hfen"], 0.1, "image"),
    ]
    s.loop_state = SimpleNamespace(iteration=2000, loss_weight_overrides={"hfen": 0.5})
    assert [w for _, _, w, _ in s._weighted_loss_specs()] == [1.0, 0.5]


def test_a_loader_undersampling_declaration_is_refused() -> None:
    import types

    import pytest

    s = SE3EquivariantNavigatorStrategy.__new__(SE3EquivariantNavigatorStrategy)
    s.config = types.SimpleNamespace(undersampling=types.SimpleNamespace(declares_no_acceleration=False))
    with pytest.raises(ValueError, match="base_acceleration"):
        s._setup_strategy_specific_components()


def test_setup_refuses_a_missing_navigator_block() -> None:
    import types

    import pytest

    s = SE3EquivariantNavigatorStrategy.__new__(SE3EquivariantNavigatorStrategy)
    s.config = types.SimpleNamespace(
        undersampling=None,
        training=types.SimpleNamespace(se3_equivariant_navigator=None),
    )
    with pytest.raises(ValueError, match=r"training\.se3_equivariant_navigator"):
        s._setup_strategy_specific_components()


def test_to_complex_reads_a_width_two_batch_as_last_dim_encoding() -> None:
    """The deleted per-strategy copy read ``[B, 2C, H, 2]`` as interleaved channels; the shared one
    prefers the trailing real/imag encoding. Real images are never 2 pixels wide, so the strategies
    keep the shared helper, but the difference is pinned here rather than hidden by a wider input."""
    real = torch.arange(2 * 4 * 2 * 2, dtype=torch.float32).reshape(2, 4, 2, 2)
    assert _to_complex(real).shape == (2, 4, 2)


def test_defect_seed_derives_from_the_run_seed_plan() -> None:
    from types import SimpleNamespace

    from spectramr.core import seeding

    cfg = SimpleNamespace(equivariance_num_rotations=3, equivariance_reduction="sum")
    prior = seeding._ACTIVE
    try:
        seeds = {}
        for master in (1, 2):
            seeding.install_plan(seeding.SeedPlan(master=master))
            loss, prov = _bare_strategy()._build_eq_defect(cfg, "SO3")
            seeds[master] = prov["seed"]
            assert (loss.seed, loss.num_rotations, loss.reduction) == (prov["seed"], 3, "sum")
        assert seeds[1] != seeds[2]
        seeding.install_plan(seeding.SeedPlan(master=1))
        assert _bare_strategy()._build_eq_defect(cfg, "SO3")[1]["seed"] == seeds[1]
    finally:
        seeding._ACTIVE = prior


def test_validation_grades_the_target_the_loss_sees(monkeypatch: pytest.MonkeyPatch) -> None:
    """``adapters.pre_loss_target`` runs on the validation target as it does in training."""
    from types import SimpleNamespace

    s = _bare_strategy()
    seen: list[torch.Tensor] = []
    monkeypatch.setattr(s, "_validation_chained_target", lambda t: 2.0 * t, raising=False)

    def _forward(target: torch.Tensor, *, seed: int):
        seen.append(target)
        return target, target, None

    monkeypatch.setattr(s, "_corrupt_and_forward", _forward)
    s.config = SimpleNamespace(data=None, validation=None)
    target = torch.randn(1, 2, 8, 8)
    s.validation_step(target, target)
    assert torch.equal(seen[0], 2.0 * target)
