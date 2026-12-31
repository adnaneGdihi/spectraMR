"""Single-application (w**2) tests for the unified VAE / VQ-VAE loss computers.

Both computers pre-multiplied each *dynamic* loss component by its weight inside
``compute`` and then handed it to ``_stack_components``, which re-applies the same
weight (``base.py`` ``total += weight * loss_val``) — a ``w**2`` double-application.

It was invisible for as long as every dynamic weight resolved to exactly 1.0 (1**2
== 1) or 0.0 (0**2 == 0), which is what every VAE arm in the repo happened to
declare. It becomes visible the moment a real weight is set: the
``ldm_two_stage_ulf_to_hf`` stage-1 arms enable SSIM at ``lambda_ssim: 0.5``, which
the pre-fix code would have silently computed at 0.25.

The equivalent fix already landed in ``UnifiedDiffusionLossComputer``; see
``test_unified_diffusion_reconstruction.py::TestSingleApplication``. These tests
pin the VAE side so it cannot regress independently.
"""

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.loss import (
    LossComponentConfig,
    LossConfigSchema,
    ReconstructionLossesConfig,
)
from spectramr.models.losses.computers.unified_vae import (
    UnifiedVAELossComputer,
    UnifiedVQVAELossComputer,
)
from tests.fixtures.run_losses import director_losses


def _computer(cls: type, config: object, **kwargs: object) -> object:
    """``cls`` built as its strategy builds it: the VAE computer reads the director's stack."""
    if cls is UnifiedVAELossComputer:
        kwargs["losses"] = director_losses(config)
    return cls(config=config, **kwargs)


class _ConstantLoss(torch.nn.Module):
    """A (pred, target) loss that always returns 1.0, so any weighting is legible."""

    def forward(self, pred, target, **kwargs):
        return torch.tensor(1.0, requires_grad=True)


def _config(**recon_kwargs) -> SimpleNamespace:
    """A minimal frozen-config stand-in carrying only the loss block."""
    return SimpleNamespace(
        losses=LossConfigSchema(
            policy={"output_domain": "image"},
            reconstruction=ReconstructionLossesConfig(lambda_l2=1.0, **recon_kwargs),
        )
    )


class TestVAESingleApplication:
    """Dynamic loss components must be weighted exactly once, not squared."""

    def test_dynamic_loss_weight_applied_exactly_once(self):
        # warmup_iterations=0 so the spatial-loss warmup gate does not zero ssim.
        config = _config(lambda_ssim=0.5, warmup_iterations=0)
        comp = UnifiedVAELossComputer(config=config, device=torch.device("cpu"), losses=director_losses(config))

        pred = torch.zeros(1, 1, 4, 4, requires_grad=True)
        target = torch.zeros(1, 1, 4, 4)

        out = comp.compute(pred, target, losses_dict={"ssim": _ConstantLoss()})

        # The stored component is RAW (1.0), never pre-multiplied.
        assert out.components["ssim"].item() == pytest.approx(1.0)

        # reconstruction (L1 on zeros) contributes 0 and there is no posterior,
        # so the KL term is absent -> the total IS the weighted ssim component.
        # Exactly once => 0.5. The pre-fix w**2 bug would give 0.25.
        assert out.total.item() == pytest.approx(0.5, abs=1e-6)
        assert out.total.item() != pytest.approx(0.25, abs=1e-6)

    def test_unit_weight_is_unchanged_by_the_fix(self):
        """The regression that hid the bug: at w == 1.0, w and w**2 agree."""
        config = _config(lambda_ssim=1.0, warmup_iterations=0)
        comp = UnifiedVAELossComputer(config=config, device=torch.device("cpu"), losses=director_losses(config))

        out = comp.compute(
            torch.zeros(1, 1, 4, 4, requires_grad=True),
            torch.zeros(1, 1, 4, 4),
            losses_dict={"ssim": _ConstantLoss()},
        )
        assert out.total.item() == pytest.approx(1.0, abs=1e-6)


class TestVQVAESingleApplication:
    """The VQ-VAE computer carried the identical pre-multiply."""

    def test_dynamic_loss_weight_applied_exactly_once(self):
        config = _config(lambda_ssim=0.5, warmup_iterations=0)
        comp = UnifiedVQVAELossComputer(config=config, device=torch.device("cpu"))

        out = comp.compute(
            torch.zeros(1, 1, 4, 4, requires_grad=True),
            torch.zeros(1, 1, 4, 4),
            losses_dict={"ssim": _ConstantLoss()},
        )

        assert out.components["ssim"].item() == pytest.approx(1.0)
        assert out.total.item() == pytest.approx(0.5, abs=1e-6)


class TestKLAnnealNamingSchism:
    """The KL warm-up never fired: config spelling != resolver spelling.

    Every VAE arm in ``experiments/`` was authored with ``enable_kl_annealing``
    / ``kl_anneal_start`` / ``kl_anneal_end`` under ``training.vae``, while
    ``_get_loss_weight`` read ``anneal_kl_beta`` / ``kl_beta_start`` /
    ``kl_beta_end``. Two independent failures stacked:

    1. ``training.vae`` was never DECLARED on the training schema, so
       ``extra='allow'`` admitted it as a raw ``dict`` and every ``getattr``
       against it returned ``None``.
    2. Even reached as a mapping, the key NAMES did not match.

    Net effect: ``anneal_kl_beta`` resolved False and beta was pinned at
    ``kl_beta_end`` (1.0) from step 0 — full KL pressure on an untrained
    encoder, which is the posterior-collapse setup warm-up exists to prevent.
    """

    @staticmethod
    def _comp(training) -> UnifiedVAELossComputer:
        config = SimpleNamespace(
            losses=LossConfigSchema(
                policy={"output_domain": "image"},
                reconstruction=ReconstructionLossesConfig(lambda_l2=1.0),
            ),
            training=training,
        )
        return UnifiedVAELossComputer(config=config, device=torch.device("cpu"), losses=director_losses(config))

    def test_yaml_spelling_on_a_raw_dict_still_anneals(self):
        """The exact shape the 26 arms ship: YAML names, un-validated dict."""
        comp = self._comp(
            SimpleNamespace(
                vae={
                    "enable_kl_annealing": True,
                    "kl_anneal_start": 0.0,
                    "kl_anneal_end": 1.0,
                    "kl_anneal_steps": 10_000,
                },
                latent=None,
            )
        )
        # Pre-fix this returned 1.0 at EVERY iteration (no ramp at all).
        assert comp._get_loss_weight("kl", iteration=0) == pytest.approx(0.0)
        assert comp._get_loss_weight("kl", iteration=5_000) == pytest.approx(0.5)
        assert comp._get_loss_weight("kl", iteration=10_000) == pytest.approx(1.0)
        # Past the schedule it saturates, never overshoots.
        assert comp._get_loss_weight("kl", iteration=99_000) == pytest.approx(1.0)

    def test_validated_schema_block_anneals_identically(self):
        """Declared `training.vae` + AliasChoices must agree with the dict path."""
        from spectramr.config.schemas.training.base import (
            TrainingStrategyConfigSchema,
        )

        training = TrainingStrategyConfigSchema(
            training_mode="vae",
            vae={
                "enable_kl_annealing": True,
                "kl_anneal_start": 0.0,
                "kl_anneal_end": 1.0,
                "kl_anneal_steps": 10_000,
            },
        )
        # The block validates into a model, not a dict -- that IS the fix.
        assert not isinstance(training.vae, dict)
        assert training.vae.anneal_kl_beta is True
        assert training.vae.kl_beta_end == pytest.approx(1.0)

        comp = self._comp(training)
        assert comp._get_loss_weight("kl", iteration=5_000) == pytest.approx(0.5)

    def test_canonical_spelling_is_not_broken_by_the_aliases(self):
        """Configs written against the resolver's names keep working."""
        comp = self._comp(
            SimpleNamespace(
                vae={
                    "anneal_kl_beta": True,
                    "kl_beta_start": 0.0,
                    "kl_beta_end": 0.5,
                    "kl_anneal_steps": 1_000,
                },
                latent=None,
            )
        )
        assert comp._get_loss_weight("kl", iteration=500) == pytest.approx(0.25)

    def test_annealing_disabled_pins_beta_at_the_end_value(self):
        """21 of the 26 arms set enable_kl_annealing: false -- unchanged."""
        comp = self._comp(
            SimpleNamespace(
                vae={"enable_kl_annealing": False, "kl_anneal_end": 1.0},
                latent=None,
            )
        )
        assert comp._get_loss_weight("kl", iteration=0) == pytest.approx(1.0)
        assert comp._get_loss_weight("kl", iteration=50_000) == pytest.approx(1.0)

    def test_vae_block_takes_precedence_over_legacy_latent(self):
        comp = self._comp(
            SimpleNamespace(
                vae={"kl_anneal_end": 0.25},
                latent=SimpleNamespace(kl_beta_end=0.75, anneal_kl_beta=None),
            )
        )
        assert comp._get_loss_weight("kl", iteration=0) == pytest.approx(0.25)

    def test_vae_bounds_fall_through_to_latent_for_unset_keys(self):
        """Declaring a schema must not let its DEFAULTS shadow the next block.

        The ldm_two_stage stage-1 arms split the schedule across both blocks:
        the beta bounds sit under ``training.vae`` and the anneal flag/steps
        under ``training.latent``. Once ``vae`` became a declared schema it
        gained defaults for the keys it does NOT set (``anneal_kl_beta=False``,
        ``kl_anneal_steps=10000``) -- and a resolver that treats "attribute
        exists" as "was configured" reads those defaults instead of falling
        through, silently switching annealing back off. Only an explicitly-set
        field may win. See ``test_vae_kl_weight_wiring.py`` for the arm-level
        guard this protects.
        """
        from spectramr.config.schemas.training.base import (
            TrainingStrategyConfigSchema,
        )

        training = TrainingStrategyConfigSchema(
            training_mode="vae",
            # bounds only -- deliberately silent on anneal flag + steps
            vae={"kl_beta_start": 1.0e-6, "kl_beta_end": 1.0e-4},
            latent={"anneal_kl_beta": True, "kl_anneal_steps": 5_000},
        )
        comp = self._comp(training)

        assert comp._get_loss_weight("kl", iteration=0) == pytest.approx(1e-6)
        assert comp._get_loss_weight("kl", iteration=5_000) == pytest.approx(1e-4)
        # Midpoint proves the ramp advances rather than sitting at either bound.
        mid = comp._get_loss_weight("kl", iteration=2_500)
        assert 1e-6 < mid < 1e-4


def test_vae_reconstruction_is_the_declared_mse_not_an_l1() -> None:
    """The declared reconstruction term is the one trained, at its declared weight (#2280)."""
    import torch
    from torch import nn

    from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema
    from spectramr.models.losses.computers.unified_vae import UnifiedVAELossComputer
    from spectramr.models.losses.weights import build_loss_weight_table

    cfg = LossConfigSchema(
        policy={"output_domain": "image"},
        image_losses=[LossComponentConfig(name="l2", weight=2.0)],
    )
    settings = SimpleNamespace(losses=cfg)
    comp = UnifiedVAELossComputer(config=settings, losses=director_losses(settings))
    comp.reconstruction_name, comp.reconstruction_loss_fn = "l2", nn.MSELoss()
    comp._loss_weight_table = build_loss_weight_table(cfg)
    out = comp.compute(torch.zeros(2, 4), torch.ones(2, 4))
    assert out.components["reconstruction"].item() == pytest.approx(1.0)
    assert out.total.item() == pytest.approx(2.0)


def test_vae_refuses_a_declared_reconstruction_weight_with_no_declared_loss() -> None:
    from types import SimpleNamespace

    from spectramr.config.schemas.loss import LossConfigSchema, ReconstructionLossesConfig
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.models.losses.computers.unified_vae import (
        _refuse_undeclared_reconstruction,
    )

    cfg = LossConfigSchema(
        reconstruction=ReconstructionLossesConfig(lambda_reconstruction=1.0)
    )
    with pytest.raises(ConfigurationError, match="no reconstruction loss is declared"):
        _refuse_undeclared_reconstruction(SimpleNamespace(losses=cfg))


def test_vq_loss_is_included_at_its_declared_weight() -> None:
    import torch

    from spectramr.config.schemas.loss import LatentLossesConfig, LossConfigSchema
    from spectramr.models.losses.computers.unified_vae import UnifiedVQVAELossComputer
    from spectramr.models.losses.weights import build_loss_weight_table

    cfg = LossConfigSchema(
        policy={"output_domain": "image"},
        latent=LatentLossesConfig(lambda_vq=0.5),
        image_losses=[LossComponentConfig(name="l2", weight=1.0)],
    )
    comp = UnifiedVQVAELossComputer(config=SimpleNamespace(losses=cfg))
    comp._loss_weight_table = build_loss_weight_table(cfg)
    out = comp.compute(torch.zeros(2, 4), torch.zeros(2, 4), vq_loss=torch.tensor(2.0))
    assert "vq_loss" in out.components
    assert out.total.item() == pytest.approx(1.0)


def _arm(rel: str):
    from pathlib import Path

    from spectramr.config.settings import TrainingSettings

    root = Path(__file__).resolve().parents[5]
    return TrainingSettings.from_yaml(str(root / "experiments/inprogress" / rel))


@pytest.mark.parametrize(
    "rel",
    [
        "ldm_two_stage_ulf_to_hf/stage1_vae_hf.yaml",
        "ldm_two_stage_ulf_to_hf/stage1_sparse_vae_slab.yaml",
        "ldm_two_stage_ulf_to_hf/stage1_slat_slab_to_volume.yaml",
    ],
)
def test_stage1_vae_arm_reconstructs_with_its_declared_l1(rel: str) -> None:
    settings = _arm(rel)
    comp = UnifiedVAELossComputer(
        config=settings, device=torch.device("cpu"), losses=director_losses(settings)
    )
    assert comp.reconstruction_name == "l1"


@pytest.mark.parametrize(
    "rel",
    [
        "vae_latent/vqvae2_brain.yaml",
        "vae_latent/experiment_54_hierarchical_vq_vae.yaml",
    ],
)
def test_declared_vq_term_fires_on_a_real_vq_arm(rel: str) -> None:
    comp = UnifiedVQVAELossComputer(config=_arm(rel), device=torch.device("cpu"))
    out = comp.compute(torch.zeros(2, 4), torch.zeros(2, 4), vq_loss=torch.tensor(2.0))
    assert out.components["vq_loss"].item() == pytest.approx(2.0)


@pytest.mark.parametrize("cls", [UnifiedVAELossComputer, UnifiedVQVAELossComputer])
def test_no_declared_reconstruction_raises(cls) -> None:
    """Decision 16: a VAE/VQ-VAE arm with no reconstruction term is refused, not latent-only."""
    from spectramr.domain.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="no reconstruction loss is declared"):
        cls(config=None, device=torch.device("cpu"))
    bare = SimpleNamespace(losses=LossConfigSchema(policy={"output_domain": "image"}))
    with pytest.raises(ConfigurationError, match="no reconstruction loss is declared"):
        cls(config=bare, device=torch.device("cpu"))
    off = SimpleNamespace(
        losses=LossConfigSchema(
            policy={"output_domain": "image"},
            image_losses=[LossComponentConfig(name="l2", weight=0.0)],
        )
    )
    with pytest.raises(ConfigurationError, match="no reconstruction loss is declared"):
        cls(config=off, device=torch.device("cpu"))


class _NaNLoss(torch.nn.Module):
    def forward(self, pred, target, **kwargs):
        return torch.tensor(float("nan"))


class TestSkippedNonFiniteTermsAreCounted:
    """A term dropped under ``no_grad`` is reported, as the diffusion and reconstruction computers do."""

    @pytest.mark.parametrize("cls", [UnifiedVAELossComputer, UnifiedVQVAELossComputer])
    def test_the_count_is_stamped_on_every_call(self, cls):
        from spectramr.models.losses.computers.base import NONFINITE_SUBSTITUTIONS_KEY

        comp = _computer(
            cls, _config(lambda_ssim=0.5, warmup_iterations=0), device=torch.device("cpu")
        )
        assert NONFINITE_SUBSTITUTIONS_KEY in cls.stamped_component_keys
        pred, target = torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)

        clean = comp.compute(pred, target, losses_dict={"ssim": _ConstantLoss()})
        assert float(clean.components[NONFINITE_SUBSTITUTIONS_KEY]) == 0.0

        with torch.no_grad():
            out = comp.compute(pred, target, losses_dict={"ssim": _NaNLoss()})
        assert torch.isfinite(out.total).all()
        assert float(out.components[NONFINITE_SUBSTITUTIONS_KEY]) == 1.0


# --------------------------------------------------------------------------- #
# Every declared term is built and trained once at its declared weight.
# --------------------------------------------------------------------------- #


class _Const(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, pred, target, **kwargs):
        return pred.sum() * 0.0 + self.value


def _list_cfg(*entries, latent=None, warmup: int = 0) -> SimpleNamespace:
    kwargs = {} if latent is None else {"latent": latent}
    return SimpleNamespace(
        losses=LossConfigSchema(
            policy={"output_domain": "image"},
            reconstruction=ReconstructionLossesConfig(warmup_iterations=warmup),
            image_losses=[LossComponentConfig(name=n, weight=w) for n, w in entries],
            **kwargs,
        )
    )


def test_vq_declared_mse_is_computed_once() -> None:
    """D2: reconstruction_name is canonical ``l2``; the builder key is ``mse``."""
    comp = UnifiedVQVAELossComputer(config=_list_cfg(("l2", 1.0)))
    pred, target = torch.zeros(2, 4, requires_grad=True), torch.ones(2, 4)
    out = comp.compute(pred, target, losses_dict={"l2": torch.nn.MSELoss()})
    assert "l2" not in out.components
    assert out.total.item() == pytest.approx(1.0)


def test_vq_declared_l1_is_kept_when_reconstruction_is_l2() -> None:
    """D3: a declared l1 that is not the reconstruction term is trained, not dropped."""
    comp = UnifiedVQVAELossComputer(config=_list_cfg(("l2", 1.0), ("l1", 0.5)))
    comp.reconstruction_name, comp.reconstruction_loss_fn = "l2", torch.nn.MSELoss()
    pred, target = torch.zeros(2, 4, requires_grad=True), torch.ones(2, 4)
    out = comp.compute(pred, target, iteration=10_000, losses_dict={"l1": _Const(4.0)})
    assert out.components["l1"].item() == pytest.approx(4.0)
    assert out.total.item() == pytest.approx(1.0 + 0.5 * 4.0)


def test_vae_declared_l1_is_kept_when_reconstruction_is_l2() -> None:
    cfg = _list_cfg(("l2", 1.0), ("l1", 0.5))
    comp = UnifiedVAELossComputer(config=cfg, losses=director_losses(cfg))
    comp.reconstruction_name, comp.reconstruction_loss_fn = "l2", torch.nn.MSELoss()
    pred, target = torch.zeros(2, 4, requires_grad=True), torch.ones(2, 4)
    out = comp.compute(pred, target, iteration=10_000, losses_dict={"l1": _Const(4.0)})
    assert out.components["l1"].item() == pytest.approx(4.0)


def test_vae_lambda_only_l1_still_reconstructs() -> None:
    """The builder builds no module for a lambda-only l1; the computer must not drop it."""
    cfg = SimpleNamespace(
        losses=LossConfigSchema(
            policy={"output_domain": "image"},
            reconstruction=ReconstructionLossesConfig(lambda_l1=1.0, warmup_iterations=0),
        )
    )
    comp = UnifiedVAELossComputer(config=cfg, losses=director_losses(cfg))
    assert comp.reconstruction_name == "l1"
    out = comp.compute(torch.zeros(2, 4, requires_grad=True), torch.ones(2, 4))
    assert out.components["reconstruction"].item() == pytest.approx(1.0)


class TestDeclaredKLWeight:
    """E: a declared kl weight scales the annealed beta; an undeclared one changes nothing."""

    @staticmethod
    def _comp(latent=None, entries=(("l2", 1.0),)) -> UnifiedVAELossComputer:
        cfg = _list_cfg(*entries, latent=latent)
        cfg.training = SimpleNamespace(
            vae={"enable_kl_annealing": True, "kl_anneal_start": 0.0, "kl_anneal_end": 1.0,
                 "kl_anneal_steps": 100},
            latent=None,
            strategy_class=None,
            training_mode=None,
        )
        return UnifiedVAELossComputer(config=cfg, losses=director_losses(cfg))

    def test_undeclared_kl_keeps_the_schedule(self) -> None:
        comp = self._comp()
        assert comp._get_loss_weight("kl", iteration=50) == pytest.approx(0.5)

    def test_lambda_kl_scales_the_schedule(self) -> None:
        from spectramr.config.schemas.loss import LatentLossesConfig

        comp = self._comp(latent=LatentLossesConfig(lambda_kl=1e-4))
        assert comp._get_loss_weight("kl", iteration=50) == pytest.approx(0.5e-4)
        assert comp._get_loss_weight("kl", iteration=100) == pytest.approx(1e-4)

    def test_a_zero_lambda_kl_is_a_zero_weight(self) -> None:
        from spectramr.config.schemas.loss import LatentLossesConfig

        comp = self._comp(latent=LatentLossesConfig(lambda_kl=0.0))
        assert comp._get_loss_weight("kl", iteration=100) == 0.0

    def test_a_kl_list_entry_scales_the_trained_term(self) -> None:
        comp = self._comp(entries=(("l2", 1.0), ("kl", 0.01)))
        mu, logvar = torch.ones(2, 3), torch.zeros(2, 3)
        out = comp.compute(
            torch.zeros(2, 4, requires_grad=True), torch.zeros(2, 4), iteration=100,
            posterior=(mu, logvar), losses_dict={"l2": torch.nn.MSELoss()},
        )
        assert out.components["kl"].item() == pytest.approx(1.5)
        assert out.total.item() == pytest.approx(0.01 * 1.5)


class _Library:
    """The CompositeGANLoss signature: real/fake images required, ``g_adv_loss`` pre-weighted."""

    def compute_generator_loss(self, fake_outputs_d, real_images, fake_images, **_):
        g = (fake_outputs_d.mean() * 0.0 + 4.0) * 0.25
        return {"g_adv_loss": g, "l1_loss": torch.tensor(99.0), "g_total_loss": g}


def _adv_vae() -> UnifiedVAELossComputer:
    from spectramr.models.losses.weights import LossWeightSpec, LossWeightTable

    cfg = _list_cfg(("l2", 1.0))
    comp = UnifiedVAELossComputer(config=cfg, losses=director_losses(cfg))
    comp._loss_weight_table = LossWeightTable(
        {
            "l2": LossWeightSpec("l2", 1.0, True, "test", False),
            "adversarial": LossWeightSpec("adversarial", 0.25, True, "test", False),
        },
        warmup_iterations=0,
        warmup_losses=frozenset(),
    )
    comp.adversarial_loss_fn = _Library()
    return comp


def test_adversarial_term_is_called_correctly_and_weighted_once() -> None:
    """F: the call raised TypeError, and stacking would have applied lambda_adv twice."""
    comp = _adv_vae()
    pred, target = torch.zeros(1, 1, 4, 4, requires_grad=True), torch.zeros(1, 1, 4, 4)
    out = comp.compute(pred, target, discriminator=lambda x: x, losses_dict={})
    assert out.components["adversarial"].item() == pytest.approx(1.0)
    assert out.total.item() == pytest.approx(1.0)


def test_a_built_adversarial_without_a_discriminator_raises() -> None:
    from spectramr.domain.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="no discriminator"):
        _adv_vae().compute(torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4))


@pytest.mark.parametrize("cls", [UnifiedVAELossComputer, UnifiedVQVAELossComputer])
def test_a_failing_declared_loss_raises_with_its_name(cls) -> None:
    """G: the broad except used to warn and drop the term for that step."""

    def broken(pred, target):
        raise IndexError("planted")

    comp = _computer(cls, _list_cfg(("l2", 1.0), ("ssim", 0.5)))
    with pytest.raises(RuntimeError, match=r"'ssim'.*planted"):
        comp.compute(torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4), losses_dict={"ssim": broken})
