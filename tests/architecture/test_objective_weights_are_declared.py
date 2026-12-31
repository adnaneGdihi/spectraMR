"""A term of a training objective takes its weight from the arm's configuration.

The scan covers the engine's term classes. A weight multiplied into a loss by hand is outside it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.architecture._objective_weights import fixed_weights, scan

STRATEGIES = Path(__file__).parents[2] / "src/spectramr/infrastructure/training/strategies"

#: Terms at factor 1 because the value already carries a configured weight, and which one.
ALREADY_WEIGHTED = {
    "ambient_diffusion_step.py::-::'loss_ambient_consistency'": "training.ambient_diffusion",
    "cyclegan_strategy.py::CycleGANTrainingStrategy::'loss_domain'": "losses.gan.domain_grl",
    "disentangled_diffusion_strategy.py::DisentangledDiffusionStrategy::'noise_mse'": "lambda_noise",
    "disentangled_vae_strategy.py::DisentangledVAETrainingStrategy::'l1_self'": "the declared losses",
    "disentangled_vae_strategy.py::DisentangledVAETrainingStrategy::'kl'": "the table's kl",
    "heteroscedastic_gan_strategy.py::HeteroscedasticGANStrategy::name": "losses.gan.heteroscedastic",
    "heteroscedastic_ulf_strategy.py::HeteroscedasticULFStrategy::'loss_var_prior'": "its block",
    "heteroscedastic_ulf_strategy.py::HeteroscedasticULFStrategy::'loss_mean_anchor'": "its block",
    "ib_vf_strategy.py::IBVFTrainingStrategy::'loss_ib'": "the information-bottleneck betas",
    "pilot_strategy.py::PILOTStrategy::'loss_gradient_feasibility'": "the codesign constraints",
    "pma_varnet_strategy.py::ConcretePMAVarNetStrategy::'loss_pma_global'": "the table's l1, ssim",
    "recoverability_vib_strategy.py::RecoverabilityVIBStrategy::'loss_rate_penalty'": "its block",
    "spin_sde_strategy.py::SpinSDEStrategy::'loss_sde_diffusion_prior'": "lambda_diffusion_prior",
    "ssdu_strategy.py::SSDUReconstructionStrategy::name": "the declared kspace_losses",
}


def test_no_term_fixes_its_weight_in_code() -> None:
    found = {site.site: site.weight for site in scan(STRATEGIES)}
    new = {site: weight for site, weight in found.items() if site not in ALREADY_WEIGHTED}
    assert not new, (
        f"{new}: weigh the term by a loss the arm declares (Term(column, of, '<loss name>') with "
        "the name in required_losses), or by a field of its training block."
    )


def test_the_exceptions_are_live() -> None:
    assert set(ALREADY_WEIGHTED) <= {site.site for site in scan(STRATEGIES)}


@pytest.mark.parametrize(
    "body",
    [
        'Term("a", f, 1.0)',
        'Term("a", f, weight=2)',
        'Term(name="a", of=f, weight=-0.5)',
        'terms.Term("a", f, 0.1)',
        'ValueTerm("a", f)',
        'ValueTerm("a", f, 0.5)',
        'PredictionTerm("a", f, 0.5)',
        'Term("a", f, LAMBDA)',
        'Term("a", f, self.lambda_a)',
        'Term("a", f, self.copied)',
        'Term("a", f, 2.0 * LAMBDA)',
    ],
)
def test_planted_a_fixed_weight_is_found(body: str) -> None:
    source = f"""
LAMBDA = 1e-3
class S:
    lambda_a: float = 0.5
    def __init__(self):
        self.copied = LAMBDA
    def _own_terms(self):
        return ({body},)
"""
    assert [w.site for w in fixed_weights(source, "s.py")] == ["s.py::S::'a'"]


@pytest.mark.parametrize(
    "body",
    [
        'Term("a", f, "l1")',
        'Term("a", f, None)',
        'ValueTerm("a", f, 0.0)',
        'Term("a", f, self.read)',
        'Term("a", f, self.lambda_block)',
        'Term("a", f, weight)',
    ],
)
def test_a_configured_weight_passes(body: str) -> None:
    source = f"""
class S:
    read: float = 0.5
    lambda_block: float = 0.5
    def __init__(self, cfg):
        self.read = float(cfg.read)
        for name in ("lambda_block",):
            setattr(self, name, getattr(cfg, name))
    def _own_terms(self, weight):
        return ({body},)
"""
    assert fixed_weights(source, "s.py") == []
