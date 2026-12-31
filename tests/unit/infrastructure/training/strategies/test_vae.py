"""VAETrainingStrategy autoencoder-target guard (2026-07 ldm_two_stage triage).

The stage-1 VAE reconstruction target MUST equal the input (an autoencoder).
The former ``target_batch = input_batch`` fallback silently rescued a
shape-mismatched target — which is exactly how a ``hf_to_ulf`` *translation*
config masqueraded as an HF autoencoder and corrupted the frozen stage-2 latent.
The guard now RAISES on a missing / empty / shape-mismatched target. These tests
pin that a matching-shape target proceeds and a mismatched / None target raises.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.core.module_utils import WRAPPER_ATTRS
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.vae import VAETrainingStrategy


class _SentinelError(Exception):
    """Raised by the mocked loss computer to prove control reached past the guard."""


def _mock_self(recon: torch.Tensor):
    """A MagicMock strategy whose generator returns (recon, mu, logvar) and whose
    loss computer raises _SentinelError — so a passing guard surfaces as _SentinelError and
    a failing guard surfaces as ValueError, cleanly distinguishing the two."""
    mock = MagicMock()
    mu = torch.zeros(recon.shape[0], 4, 1, 1)
    logvar = torch.zeros(recon.shape[0], 4, 1, 1)
    mock.env.generator = MagicMock(return_value=(recon, mu, logvar))
    mock.precision_manager.prepare_latent_for_kl_computation = MagicMock(return_value=(mu, logvar))
    mock.env.losses = {}
    mock.loss_computer.compute = MagicMock(side_effect=_SentinelError)
    return mock


def _losses(mock, x, target, epoch: int = 0, iteration: int = 0) -> dict:
    """The real step over the collaborators the test put on ``mock``."""
    s = object.__new__(VAETrainingStrategy)
    s.loop_state = LoopState(iteration=iteration)
    for name in ("env", "config", "loss_computer", "precision_manager", "_compute_training_metrics"):
        setattr(s, name, getattr(mock, name))
    s._kl_window, s._kl_window_skip_noted = mock._kl_window, mock._kl_window_skip_noted
    return s._compute_losses_impl(x, target, epoch=epoch, iteration=iteration)


def test_compute_losses_matching_target_passes_guard() -> None:
    inp = torch.randn(1, 1, 32, 32)
    recon = torch.randn(1, 1, 32, 32)  # same shape as target below
    mock = _mock_self(recon)
    # target matches recon → guard must NOT raise ValueError; control reaches the
    # loss computer (our sentinel), proving the autoencoder objective was accepted.
    with pytest.raises(_SentinelError):
        _losses(mock, inp, torch.randn(1, 1, 32, 32))


def test_compute_losses_mismatched_target_raises() -> None:
    inp = torch.randn(1, 1, 32, 32)
    recon = torch.randn(1, 1, 32, 32)
    mock = _mock_self(recon)
    with pytest.raises(ValueError, match="target ≡ input"):
        _losses(mock, inp, torch.randn(1, 1, 16, 16))


def test_compute_losses_none_target_raises() -> None:
    inp = torch.randn(1, 1, 32, 32)
    recon = torch.randn(1, 1, 32, 32)
    mock = _mock_self(recon)
    with pytest.raises(ValueError, match="missing or shape-mismatched"):
        _losses(mock, inp, None)


class TestBareTensorPosteriorRecovery:
    """A VAE that returns a BARE TENSOR but caches its posterior must still get a KL.

    ``slat_vae_slab_to_volume`` returns a plain tensor from ``forward`` (its
    structured return is behind an opt-in ``return_structured=True`` that this path
    never passes) and exposes the posterior via ``last_aux()``. The strategy used to
    fall straight through to dummy ZERO mu/logvar, making KL identically 0: the beta
    schedule was routed correctly and then multiplied a constant zero, so the "VAE"
    trained as a plain autoencoder with an unregularised latent (pitfalls #9/#16).
    """

    @staticmethod
    def _loss_output():
        """A real-enough LossOutput: the strategy reads .total.device downstream."""
        return SimpleNamespace(
            total=torch.tensor(1.0, requires_grad=True), components={}, metrics={}
        )

    @classmethod
    def _mock_with_last_aux(cls, recon, mu, logvar):
        mock = MagicMock()
        mock.env.generator = MagicMock(return_value=recon)  # BARE tensor
        # A MagicMock fabricates every wrapper attribute; pin them to None so
        # unwrap_model treats this as a bare module, as a real generator is.
        for wrapper_attr in WRAPPER_ATTRS:
            setattr(mock.env.generator, wrapper_attr, None)
        mock.env.generator.last_aux = MagicMock(
            return_value={"mu": mu, "logvar": logvar, "s_coarse": None}
        )
        # Identity precision manager so we can assert on the values that arrive.
        mock.precision_manager.prepare_latent_for_kl_computation = MagicMock(
            side_effect=lambda m, lv: (m, lv)
        )
        mock.env.losses = {}
        mock.loss_computer.compute = MagicMock(return_value=cls._loss_output())
        mock._validation_chained_pair = lambda inp, tgt: (inp, tgt)
        mock.config.model.model_domain = "image"
        mock.config.model.input_type = "image"
        mock.config.adapters = None
        return mock

    def test_posterior_is_pulled_from_last_aux(self) -> None:
        inp = torch.randn(1, 1, 32, 32)
        recon = torch.randn(1, 1, 32, 32)
        mu = torch.full((1, 8, 4, 4), 0.5)
        logvar = torch.full((1, 8, 4, 4), -0.25)

        mock = self._mock_with_last_aux(recon, mu, logvar)
        _losses(mock, inp, recon.clone())

        posterior = mock.loss_computer.compute.call_args.kwargs["posterior"]
        got_mu, got_logvar = posterior

        # The REAL posterior arrived — not the 1-element zero dummy.
        assert torch.equal(got_mu, mu)
        assert torch.equal(got_logvar, logvar)
        # The pre-fix bug in one assertion: a zero posterior yields KL == 0 exactly.
        assert got_mu.abs().sum() > 0

    def test_the_real_posterior_fills_the_per_latent_kl_window(self) -> None:
        from spectramr.infrastructure.training.utils.metric_windows import LatentKLWindow

        inp, recon = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
        mu, logvar = torch.randn(2, 3, 2, 2), torch.randn(2, 3, 2, 2)
        mock = self._mock_with_last_aux(recon, mu, logvar)
        mock._kl_window = LatentKLWindow("cpu")
        _losses(mock, inp, recon.clone())
        got = torch.stack(list(mock._kl_window.drain().values()))[:3]
        expected = (0.5 * (mu**2 + logvar.exp() - logvar - 1)).mean(dim=(0, 2, 3))
        torch.testing.assert_close(got, torch.sort(expected, descending=True).values)

    def test_plain_non_vae_model_still_gets_a_zero_posterior(self) -> None:
        """A model with no ``last_aux`` (e.g. a bare UNet) keeps the old behaviour:
        reconstruction-only with a zero KL contribution, not a crash."""
        inp = torch.randn(1, 1, 32, 32)
        recon = torch.randn(1, 1, 32, 32)

        mock = MagicMock()
        mock.env.generator = MagicMock(return_value=recon)
        # A MagicMock auto-creates attributes, so last_aux must be explicitly absent.
        del mock.env.generator.last_aux
        mock.precision_manager.prepare_latent_for_kl_computation = MagicMock(
            side_effect=lambda m, lv: (m, lv)
        )
        mock.env.losses = {}
        mock.loss_computer.compute = MagicMock(return_value=self._loss_output())

        _losses(mock, inp, recon.clone())

        got_mu, got_logvar = mock.loss_computer.compute.call_args.kwargs["posterior"]
        assert torch.count_nonzero(got_mu) == 0
        assert torch.count_nonzero(got_logvar) == 0
        # The placeholder posterior is never ranked as a collapsed latent.
        mock._kl_window.update.assert_not_called()

    def test_validation_reads_the_cached_posterior(self) -> None:
        """Validation KL is non-zero for a bare-tensor VAE that caches its posterior (#2362)."""
        recon = torch.randn(1, 1, 32, 32)
        mu = torch.full((1, 8, 4, 4), 0.5)
        logvar = torch.full((1, 8, 4, 4), -0.25)
        mock = self._mock_with_last_aux(recon, mu, logvar)
        mock._get_validation_metrics_computer = MagicMock()
        mock._get_validation_metrics_computer.return_value.compute.return_value = {}
        mock._orthogonality_loss = MagicMock(return_value=None)
        mock._convert_metrics_to_floats = lambda m: m

        metrics = VAETrainingStrategy.validation_step(
            mock, None, input_batch=torch.randn(1, 1, 32, 32), target_batch=recon.clone()
        )
        assert metrics["kl_divergence"] > 0

    def test_validation_reports_the_models_own_kl(self) -> None:
        recon = torch.randn(1, 1, 8, 8)
        mock = self._mock_with_last_aux(recon, None, None)
        mock.env.generator.return_value = {
            "reconstruction": recon,
            "kl_override": torch.tensor(3.5),
        }
        mock._get_validation_metrics_computer = MagicMock()
        mock._get_validation_metrics_computer.return_value.compute.return_value = {}
        mock._orthogonality_loss = MagicMock(return_value=None)
        mock._convert_metrics_to_floats = lambda m: m
        metrics = VAETrainingStrategy.validation_step(
            mock, None, input_batch=torch.randn(1, 1, 8, 8), target_batch=recon.clone()
        )
        assert float(metrics["kl_divergence"]) == 3.5
        assert "latent_std" not in metrics

    def test_validation_pins_the_reparameterisation_draw_per_batch(self) -> None:
        """A VAE that samples in eval mode scores one batch identically on two passes."""

        class _Sampling(torch.nn.Module):
            def forward(self, x: torch.Tensor):
                mu = torch.zeros(x.shape[0], 2)
                return x + torch.randn_like(x), mu, mu

        mock = MagicMock()
        mock._validation_chained_pair = lambda inp, tgt: (inp, tgt)
        mock.config.model.model_domain = "image"
        mock.config.model.input_type = "image"
        mock.config.adapters = None
        mock.env.generator = _Sampling()
        seen = []
        mock._get_validation_metrics_computer.return_value.compute = (
            lambda pred, target: seen.append(pred.clone()) or {}
        )
        mock._orthogonality_loss = MagicMock(return_value=None)
        mock._convert_metrics_to_floats = lambda m: m
        x = torch.zeros(1, 1, 8, 8)
        torch.manual_seed(11)
        before = torch.get_rng_state()
        for _ in range(2):
            VAETrainingStrategy.validation_step(
                mock, None, input_batch=x, target_batch=x.clone(), batch_idx=4
            )
        assert torch.equal(seen[0], seen[1])
        assert torch.equal(torch.get_rng_state(), before)

        VAETrainingStrategy.validation_step(
            mock, None, input_batch=x, target_batch=x.clone(), batch_idx=5
        )
        assert not torch.equal(seen[0], seen[2])


class TestKLTelemetryAndStructuralPrior:
    """#642: g_loss_kl read a key the computer never writes; the SLAT prior never trained."""

    def test_g_loss_kl_reports_the_computer_kl_term(self) -> None:
        recon = torch.randn(1, 1, 8, 8)
        mock = TestBareTensorPosteriorRecovery._mock_with_last_aux(
            recon, torch.zeros(1, 2, 2, 2), torch.zeros(1, 2, 2, 2)
        )
        kl = torch.tensor(0.75)
        mock.loss_computer.compute = MagicMock(
            return_value=SimpleNamespace(total=torch.tensor(1.0), components={"kl": kl}, metrics={})
        )
        out = _losses(mock, recon, recon.clone())
        assert out["g_loss_kl"] is kl

    def test_structural_prior_reaches_the_total(self) -> None:
        class _PriorVAE(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def last_aux(self) -> dict:
                return {"mu": torch.ones(1, 2), "logvar": torch.zeros(1, 2)}

            def structural_prior_loss(self, target: torch.Tensor) -> torch.Tensor:
                return torch.tensor(0.25)

        x = torch.randn(1, 1, 8, 8)
        mock = TestBareTensorPosteriorRecovery._mock_with_last_aux(x, None, None)
        mock.env.generator = _PriorVAE()
        mock.loss_computer.compute = MagicMock(
            return_value=SimpleNamespace(total=torch.tensor(1.0), components={}, metrics={})
        )
        out = _losses(mock, x, x.clone())
        assert out["structural_prior"] == 0.25
        assert out["g_total_loss"] == 1.25
        strategy = object.__new__(VAETrainingStrategy)
        strategy.env = SimpleNamespace(generator=_PriorVAE())
        assert "structural_prior" in strategy.declared_metric_keys()


# --------------------------------------------------------------------------- #
# VQVAETrainingStrategy: the train-metric iteration seam (#1937)
#
# ``VQVAETrainingStrategy._compute_losses_impl`` fed the metric throttle
# ``getattr(self.env, "step", 0)``. ``TrainingEnvironment`` is ``frozen=True`` and
# declares no ``step``, so the value was a constant 0 -- and ``0 % interval == 0`` for
# every interval, so the host-syncing SSIM/PSNR/MAE were recomputed on EVERY step.
#
# The guard that existed to forbid exactly this line
# (``test_train_metric_step_wiring.py``) named this module and passed green: its walk
# returned on the first class ``inspect.getmembers`` yields, alphabetically
# ``VAETrainingStrategy`` (lines 118-301), and never reached ``VQVAETrainingStrategy``
# (lines 525-620) where the read lived. That walk is fixed in the same change; these
# tests observe the value arrive (non-negotiable 16) rather than reading the source.
# --------------------------------------------------------------------------- #

from spectramr.infrastructure.training.strategies.vae import VQVAETrainingStrategy  # noqa: E402

#: Not 0, and not the schema-default train_metric_interval.
_LIVE_ITERATION = 1337


def _vqvae_with_spy(iteration: int):
    """A VQ-VAE stitched with only what the hook's metric branch touches."""
    s = VQVAETrainingStrategy.__new__(VQVAETrainingStrategy)
    # A plain-tensor generator output keeps vq_loss/perplexity None, so the
    # precision manager is not on this path.
    s.state = SimpleNamespace(generator=lambda x: x, model=None)
    s.env = SimpleNamespace(losses={})
    s.config = SimpleNamespace()
    s._loss_dict_reuse = {}
    s.loop_state = LoopState(iteration=iteration, epoch=1)
    s.loss_computer = SimpleNamespace(
        compute=lambda **kw: SimpleNamespace(
            total=torch.zeros((), requires_grad=True), components={}
        )
    )
    seen: list[int] = []

    def _spy(pred, target, config, current_step):
        seen.append(current_step)
        return {}

    s._compute_training_metrics = _spy
    return s, seen


@pytest.mark.unit
def test_vqvae_train_metrics_receive_the_live_iteration_not_a_frozen_zero() -> None:
    strategy, seen = _vqvae_with_spy(_LIVE_ITERATION)
    x = torch.rand(1, 1, 8, 8)
    strategy._compute_losses_impl(input_batch=x, target_batch=x, epoch=1)
    assert seen == [_LIVE_ITERATION], (
        "the train-metric throttle must be fed the live loop iteration; frozen at 0 "
        "it recomputed SSIM/PSNR/MAE on every step (pitfall #16, #1937)"
    )


@pytest.mark.unit
def test_vqvae_iteration_advances_with_the_loop() -> None:
    strategy, seen = _vqvae_with_spy(0)
    x = torch.rand(1, 1, 8, 8)
    strategy._compute_losses_impl(input_batch=x, target_batch=x, epoch=0)
    strategy.loop_state.iteration = _LIVE_ITERATION
    strategy._compute_losses_impl(input_batch=x, target_batch=x, epoch=0)
    assert seen == [0, _LIVE_ITERATION]


# ---------------------------------------------------------------------------
# pillar_05: the orthogonality term and the deterministic-AE comparator.
# ---------------------------------------------------------------------------

_P05 = "experiments/inprogress/pillars/exp_pillar_05_{}.yaml"


def _p05_strategy(arm: str, *, deterministic: bool, losses: dict) -> VAETrainingStrategy:
    from spectramr.config.settings import TrainingSettings
    from spectramr.models.vae.vae import VAE
    from tests.utils.mock_environment import create_mock_training_env

    torch.manual_seed(0)
    model = VAE(in_channels=1, latent_dim=8, hidden_dims=(8, 8, 8, 8), deterministic=deterministic)
    env = create_mock_training_env(
        config=TrainingSettings.from_yaml(_P05.format(arm)), device="cpu", generator=model
    )
    env.losses = losses
    return VAETrainingStrategy(
        env=env, logging_service=MagicMock(), metrics_service=MagicMock(), checkpoint_service=MagicMock()
    )


def _ortho_losses() -> dict:
    from spectramr.models.losses.latent_orthogonality_loss import LatentOrthogonalityLoss

    return {"l2": torch.nn.MSELoss(), "latent_orthogonality": LatentOrthogonalityLoss(split=4)}


def test_the_orthogonality_term_reaches_the_vae_objective() -> None:
    st = _p05_strategy("complex_vae_disentangle", deterministic=False, losses=_ortho_losses())
    st._compute_training_metrics = lambda **_: {}  # ms_ssim needs > 160 px
    x = torch.rand(2, 1, 32, 32)
    out = st._compute_losses_impl(x, x.clone(), 0, iteration=1)
    assert out["latent_orthogonality"] > 0
    # The declared list weight, not 0: the term moves the objective.
    assert st.loss_computer._get_loss_weight("latent_orthogonality", 0, iteration=1) == 0.1
    out["g_total_loss"].backward()


def test_validation_reports_the_orthogonality_residual() -> None:
    st = _p05_strategy("complex_vae_disentangle", deterministic=False, losses=_ortho_losses())
    st._get_validation_metrics_computer = MagicMock()
    st._get_validation_metrics_computer.return_value.compute.return_value = {}
    x = torch.rand(2, 1, 32, 32)
    metrics = st.validation_step(None, input_batch=x, target_batch=x.clone())
    assert metrics["latent_orthogonality"] >= 0.0


def test_a_deterministic_vae_with_a_kl_weight_is_refused() -> None:
    """Planted: the treatment's KL schedule (0 -> 1) on a z = mu model."""
    with pytest.raises(ValueError, match="deterministic: true decodes z = mu"):
        _p05_strategy("complex_vae_disentangle", deterministic=True, losses={})


def test_the_deterministic_ae_comparator_is_accepted() -> None:
    st = _p05_strategy("control_deterministic_ae", deterministic=True, losses={})
    assert st.loss_computer._get_loss_weight("kl", 0, iteration=10**6) == 0.0


def test_the_orthogonality_term_refuses_a_batch_of_one() -> None:
    st = object.__new__(VAETrainingStrategy)
    st.env = SimpleNamespace(generator=torch.nn.Identity(), losses=_ortho_losses())
    st.config = SimpleNamespace(data=SimpleNamespace(loader=SimpleNamespace(batch_size=1)))
    with pytest.raises(ValueError, match="no second sample"):
        st._refuse_inconsistent_latent_knobs()


def test_the_vae_strategies_declare_the_computers_stamped_count():
    """Both steps forward the computer's components, so its stamped key is a CSV column."""
    from spectramr.models.losses.computers.base import NONFINITE_SUBSTITUTIONS_KEY
    from spectramr.models.losses.computers.unified_vae import (
        UnifiedVAELossComputer,
        UnifiedVQVAELossComputer,
    )
    from spectramr.pipelines.training.loop.csv_columns import resolve_producer_declared_columns

    for strategy_cls, computer_cls in (
        (VAETrainingStrategy, UnifiedVAELossComputer),
        (VQVAETrainingStrategy, UnifiedVQVAELossComputer),
    ):
        strategy = strategy_cls.__new__(strategy_cls)
        strategy.loss_computer = computer_cls.__new__(computer_cls)
        assert NONFINITE_SUBSTITUTIONS_KEY in resolve_producer_declared_columns(strategy)


@pytest.mark.parametrize("strategy_cls", [VAETrainingStrategy, VQVAETrainingStrategy])
def test_validation_grades_against_the_chained_target(strategy_cls) -> None:
    """base.train_step fits the ``pre_loss_target`` output; validation must grade the same tensor."""
    mock = MagicMock()
    mock.env.generator = lambda x: x
    mock._validation_chained_pair = lambda inp, tgt: (inp, tgt + 1.0)
    mock.config.model.model_domain = "image"
    mock.config.model.input_type = "image"
    mock.config.adapters = None
    graded = []
    mock._get_validation_metrics_computer.return_value.compute = (
        lambda pred, target: graded.append(target.clone()) or {}
    )
    mock._orthogonality_loss = MagicMock(return_value=None)
    mock._convert_metrics_to_floats = lambda m: m
    x = torch.zeros(1, 1, 8, 8)
    strategy_cls.validation_step(mock, None, input_batch=x, target_batch=x.clone())
    assert torch.equal(graded[0], x + 1.0)


# ---------------------------------------------------------------------------
# One iteration source and one KL-weight owner for the loss computers.
# ---------------------------------------------------------------------------


def test_vqvae_passes_the_live_iteration_to_the_loss_computer() -> None:
    """D1: frozen at 0, a warm-up-gated ``l1`` reconstruction weighed 0.0 all run."""
    strategy, _ = _vqvae_with_spy(_LIVE_ITERATION)
    seen: dict = {}

    def _compute(**kw):
        seen.update(kw)
        return SimpleNamespace(total=torch.zeros((), requires_grad=True), components={})

    strategy.loss_computer = SimpleNamespace(compute=_compute)
    x = torch.rand(1, 1, 8, 8)
    strategy._compute_losses_impl(input_batch=x, target_batch=x, epoch=1)
    assert seen["iteration"] == _LIVE_ITERATION


def test_kl_override_is_weighted_by_the_computers_kl_weight() -> None:
    """H: the override used the static table weight while the computer's KL used beta."""
    x = torch.randn(1, 1, 8, 8)
    mock = TestBareTensorPosteriorRecovery._mock_with_last_aux(x, None, None)
    mock.env.generator = MagicMock(
        return_value={"reconstruction": x.clone(), "kl_override": torch.tensor(2.0)}
    )
    mock._compute_training_metrics = MagicMock(return_value={})
    asked: list = []

    def _weight(name, epoch, iteration):
        asked.append((name, iteration))
        return 0.25

    mock.loss_computer._get_loss_weight = _weight
    out = _losses(mock, x, x.clone(), iteration=7)
    assert asked == [("kl", 7)]
    assert out["g_total_loss"].item() == pytest.approx(1.0 + 0.25 * 2.0)


# ---------------------------------------------------------------------------
# Structural terms are declared: what the computer stacks is what the class owns.
# ---------------------------------------------------------------------------

_STRUCTURAL = {
    VAETrainingStrategy: {"reconstruction", "kl"},
    VQVAETrainingStrategy: {"reconstruction", "vq_loss"},
}

#: Every inprogress/active arm that resolves to a VAE strategy (census 2026-11-20).
_VAE_ARMS = (
    "active/experiment_24_wavelet_fourier_kan_vae.yaml",
    "active/experiment_93_fourier_vs._wavelet_kan_vae.yaml",
    "inprogress/diffusion/experiment_59a_stage1_autoencoder_kl_m4raw.yaml",
    "inprogress/dummy/dummy_vae.yaml",
    "inprogress/dummy/dummy_vqvae.yaml",
    "inprogress/ldm_two_stage_ulf_to_hf/stage1_slat_slab_to_volume.yaml",
    "inprogress/ldm_two_stage_ulf_to_hf/stage1_sparse_vae_slab.yaml",
    "inprogress/ldm_two_stage_ulf_to_hf/stage1_vae_hf.yaml",
    "inprogress/pillars/exp_pillar_05_complex_vae_disentangle.yaml",
    "inprogress/pillars/exp_pillar_05_control_deterministic_ae.yaml",
    "inprogress/pillars/exp_pillar_05_control_no_ortho.yaml",
    "inprogress/vae_latent/experiment_124_conditional_continual_vae.yaml",
    "inprogress/vae_latent/experiment_24_wavelet_fourier_kan_vae.yaml",
    "inprogress/vae_latent/experiment_54_hierarchical_vq_vae.yaml",
    "inprogress/vae_latent/experiment_93_fourier_vs._wavelet_kan_vae.yaml",
    "inprogress/vae_latent/hyperspherical_vae.yaml",
    "inprogress/vae_latent/ladder_vae_brain.yaml",
    "inprogress/vae_latent/moe_vae.yaml",
    "inprogress/vae_latent/moe_vae_single_decoder_matched.yaml",
    "inprogress/vae_latent/plain_vae.yaml",
    "inprogress/vae_latent/plain_vae_latent16.yaml",
    "inprogress/vae_latent/vqvae2_brain.yaml",
)


def _arm(path: str):
    from spectramr.config.settings import TrainingSettings

    return TrainingSettings.from_yaml(f"experiments/{path}")


@pytest.mark.parametrize(
    ("strategy_cls", "arm"),
    [
        (VAETrainingStrategy, "inprogress/pillars/exp_pillar_05_complex_vae_disentangle.yaml"),
        (VQVAETrainingStrategy, "inprogress/vae_latent/experiment_54_hierarchical_vq_vae.yaml"),
    ],
)
def test_every_structural_term_the_computer_stacks_is_declared_inline(strategy_cls, arm) -> None:
    """The step-0 sink sees exactly the names the class declares, so verify-run adds none."""
    from spectramr.core.step0_probe import LossTermSink, armed
    from spectramr.infrastructure.training.strategies.loss_folding import declared_inline_losses
    from spectramr.models.losses.computers.unified_vae import (
        UnifiedVAELossComputer,
        UnifiedVQVAELossComputer,
    )
    from spectramr.models.losses.weights import canonical_loss_name
    from tests.fixtures.run_losses import director_losses

    computer_cls = (
        UnifiedVQVAELossComputer
        if strategy_cls is VQVAETrainingStrategy
        else UnifiedVAELossComputer
    )
    settings = _arm(arm)
    losses = {"losses": director_losses(settings)} if computer_cls is UnifiedVAELossComputer else {}
    computer = computer_cls(settings, torch.device("cpu"), **losses)
    x = torch.rand(1, 1, 8, 8, requires_grad=True)
    posterior = (torch.zeros(1, 4, requires_grad=True), torch.zeros(1, 4, requires_grad=True))
    sink = LossTermSink()
    with armed(sink):
        computer.compute(
            x,
            torch.rand(1, 1, 8, 8),
            iteration=10**6,
            losses_dict={},
            posterior=posterior,
            vq_loss=x.mean(),
        )
    stacked = {canonical_loss_name(o.name) for o in sink.observations}
    assert stacked == _STRUCTURAL[strategy_cls] == declared_inline_losses(strategy_cls)


@pytest.mark.parametrize("arm", _VAE_ARMS)
def test_no_arm_declares_a_structural_name_on_a_loss_list(arm: str) -> None:
    """The precondition for an unchanged fold plan and witness verdict on every VAE arm."""
    from spectramr.infrastructure.training.strategies.loss_folding import declared_inline_losses
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.models.losses.weights import canonical_loss_name

    settings = _arm(arm)
    cls = TrainingStrategyFactory().get_strategy_class(settings)
    assert cls in _STRUCTURAL
    listed = {
        canonical_loss_name(
            e.name if hasattr(e, "name") else e["name"] if isinstance(e, dict) else e
        )
        for lst in ("image_losses", "kspace_losses", "complex_losses", "latent_losses")
        for e in getattr(settings.losses, lst, None) or ()
    }
    assert not listed & declared_inline_losses(cls)


class _TinyAuxVAE(torch.nn.Module):
    """A real two-conv VAE that caches its posterior for ``last_aux``, as slat_vae does."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = torch.nn.Conv2d(1, 4, 1)
        self.dec = torch.nn.Conv2d(2, 1, 1)
        self._aux: dict[str, torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        self._aux = {"mu": h[:, :2], "logvar": h[:, 2:]}
        return self.dec(h[:, :2])

    def last_aux(self) -> dict[str, torch.Tensor] | None:
        return self._aux


def _strategy_on(model: torch.nn.Module, window, losses: list[torch.Tensor]) -> MagicMock:
    """The strategy's real loss path around a real model and a real MSE + KL objective."""

    def compute(*, pred, target, posterior, **_kwargs):
        mu, logvar = posterior
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
        total = torch.nn.functional.mse_loss(pred, target) + 1e-3 * kl
        losses.append(total)
        return SimpleNamespace(total=total, components={"kl": kl}, metrics={})

    mock = MagicMock()
    mock.env.generator = model
    mock.precision_manager.prepare_latent_for_kl_computation = lambda m, lv: (m.float(), lv.float())
    mock.env.losses = {}
    mock.loss_computer.compute = MagicMock(side_effect=compute)
    mock._kl_window = window
    mock._kl_window_skip_noted = False
    return mock


@pytest.mark.parametrize("mode", ["eval", "no_grad"])
def test_the_kl_window_ignores_eval_and_no_grad_steps(mode: str) -> None:
    from spectramr.infrastructure.training.utils.metric_windows import LatentKLWindow

    model, window = _TinyAuxVAE(), LatentKLWindow("cpu")
    strategy = _strategy_on(model, window, [])
    x = torch.randn(2, 1, 4, 4)
    if mode == "eval":
        model.eval()
        _losses(strategy, x, x.clone())
    else:
        with torch.no_grad():
            _losses(strategy, x, x.clone())
    assert window._steps == 0
    model.train()
    _losses(strategy, x, x.clone())
    assert window._steps == 1


def test_the_kl_window_leaves_losses_and_weights_bit_identical() -> None:
    from spectramr.infrastructure.training.utils.metric_windows import LatentKLWindow

    def run(window) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        torch.manual_seed(0)
        model, losses = _TinyAuxVAE(), []
        strategy = _strategy_on(model, window, losses)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        x = torch.randn(2, 1, 4, 4)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            _losses(strategy, x, x.clone(), iteration=step)
            losses[-1].backward()
            opt.step()
        return [loss.detach() for loss in losses], [p.detach().clone() for p in model.parameters()]

    with_window, without = run(LatentKLWindow("cpu")), run(None)
    for a, b in zip(with_window[0] + with_window[1], without[0] + without[1], strict=True):
        assert torch.equal(a, b)


def test_a_step_with_a_kl_term_copies_no_scalar_from_the_host(monkeypatch) -> None:
    """``components.get("kl", torch.tensor(0.0, device=...))`` built its default on every step."""
    strategy = _p05_strategy("complex_vae_disentangle", deterministic=False, losses=_ortho_losses())
    monkeypatch.setattr(strategy, "_compute_training_metrics", lambda **_: {})
    x = torch.rand(2, 1, 32, 32)
    monkeypatch.setattr(torch, "tensor", MagicMock(side_effect=AssertionError("host copy")))
    out = strategy._compute_losses_impl(x, x.clone(), 0, iteration=1)
    assert out["g_loss_kl"] is out["kl"]
