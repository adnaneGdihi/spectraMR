"""Unit tests for DisentangledVAETrainingStrategy."""

from unittest.mock import MagicMock

import pytest
import torch

from spectramr.infrastructure.training.strategies.disentangled_vae_strategy import (
    DisentangledVAETrainingStrategy,
)


@pytest.fixture
def mock_env():
    """Create a mock training environment (NEW API - env only)."""
    env = MagicMock()
    env.device = torch.device("cpu")

    # Mock generator (DisentangledVAE)
    gen = MagicMock()
    # Mock forward: (recon, mu, logvar)
    gen.return_value = (torch.randn(2, 1, 64, 64), torch.randn(2, 4), torch.randn(2, 4))
    # Mock reparameterize, decode
    gen.reparameterize = MagicMock(return_value=torch.randn(2, 4))
    gen.decode = MagicMock(return_value=torch.randn(2, 1, 64, 64))
    del gen.module  # Prevent hasattr(gen, "module") from returning True
    gen.training = True
    gen.train = MagicMock()
    env.generator = gen
    env.models = {"generator": gen}

    # Mock context/losses
    env.context = MagicMock()
    env.context.loss_fn = {}

    # Mock config
    env.config = MagicMock()
    env.config.training.kl_anneal_end = 0.01
    env.config.training.disentangled_vae = None  # schema default (no physics axis)
    env.config.optimization.optimizer.learning_rate = 1e-4
    # schema defaults; bare MagicMock fails StandardOptimizerStepper's raise-on-unknown
    env.config.optimization.gradient.clip.enabled = False
    env.config.optimization.gradient.activation_offload = "none"
    env.config.optimization.gradient.clip.method = "norm"
    env.config.optimization.gradient.clip.value = 1.0
    # mixed_precision.py validates amp_dtype against a fixed set; a bare
    # MagicMock fails it (stale-fixture repair, 2026-07-01).
    env.config.optimization.precision.dtype = "float32"
    env.config.model.model_type = "disentangled_vae"
    # Concrete numeric values needed by UnifiedReconstructionLossComputer's
    # `iteration < warmup_iterations` comparison; without them the
    # MagicMock attribute returns a MagicMock and the `<` comparison fails.
    env.config.losses.reconstruction.warmup_iterations = 0
    env.config.losses.l1.warmup_iterations = 0
    env.config.losses.l2.warmup_iterations = 0
    env.config.losses.warmup_iterations = 0
    env.model_type = "disentangled_vae"

    return env


@pytest.fixture
def strategy(mock_env):
    """Instantiate DisentangledVAETrainingStrategy (NEW API - env only)."""
    return DisentangledVAETrainingStrategy(env=mock_env)


def test_initialization(strategy):
    """Test initialization."""
    assert strategy is not None


# ── Full loss flow ────────────────────────────────────────────────────────
#
# This used to be skipped as "requires the full UnifiedReconstructionLossComputer
# stack ... coverage of the actual VAE flow lives in tests/integration/". There is
# no such coverage: nothing under tests/integration/ exercises this strategy, and
# the sibling reason naming ``tests/integration/test_disentangled_vae_validation.py``
# points at a file that does not exist. So the strategy's own loss arithmetic —
# the only thing this unit test can own — went unchecked.
#
# The loss COMPUTER has its own tests; what belongs here is how the strategy
# combines its outputs. Stubbing ``compute`` to return a real L1 total is one
# line, not a reimplementation of the loss layer, and it makes the weighted-sum
# contract assertable instead of merely asserting five dict keys exist.


class _TinyVAE(torch.nn.Module):
    """Minimal generator honouring the strategy's documented API contract:
    returns ``(recon, mu, logvar)`` and exposes ``encode_content`` / ``decode``."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, x, phys, return_content=False):
        z = self.conv(x)
        mu = x.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1).expand(-1, 4)
        out = (z, mu, torch.zeros_like(mu))
        return (*out, z) if return_content else out

    def encode_content(self, x):
        return self.conv(x)

    def decode(self, z, phys):
        return self.conv(z)


@pytest.fixture
def flow_strategy():
    """A real strategy instance with only the collaborators the flow needs.

    Built via ``__new__`` (the pattern in test_disentangled_vae_strategy_contract)
    so no DI bootstrap runs, but every method under test is the real one.
    """
    from types import SimpleNamespace

    from spectramr.models.losses.registry import create_loss

    s = DisentangledVAETrainingStrategy.__new__(DisentangledVAETrainingStrategy)
    s.loop_state = LoopState()
    s.device = torch.device("cpu")
    s.env = SimpleNamespace(generator=_TinyVAE(), losses={})
    s.config = SimpleNamespace(
        model=SimpleNamespace(model_type="disentangled_mri"),
        training=SimpleNamespace(kl_anneal_end=0.01),
    )
    s._anatomy_criterion = create_loss("l2")
    s._term_weights = {"w_translation": 10.0, "w_anatomy": 5.0, "w_perceptual": 0.1}
    s._loss_dict_reuse = {}
    # The loss computer has its own suite; here it only has to return a real
    # scalar so the strategy's weighted sum is exercised on live tensors.
    s.loss_computer = SimpleNamespace(
        compute=lambda pred, target, epoch, iteration, losses_dict: SimpleNamespace(
            total=torch.nn.functional.l1_loss(pred, target)
        )
    )
    s._live_loss_weight = lambda name: 1.0
    s._compute_training_metrics = lambda **kw: {}
    return s


def test_compute_losses_impl_full_flow(flow_strategy):
    """Every declared term is produced, finite, and differentiable."""
    img_64 = torch.randn(2, 1, 16, 16)
    img_3t = torch.randn(2, 1, 16, 16)

    losses = flow_strategy._compute_losses_impl(img_64, img_3t, epoch=0)

    for key in ("g_total_loss", "l1_self", "l_trans", "l_anat", "kl"):
        assert key in losses, f"missing loss term {key!r}"
        assert torch.isfinite(losses[key]).all(), f"{key} is not finite"
    assert losses["g_total_loss"].requires_grad, "total loss is detached from the graph"


def test_total_loss_is_the_documented_weighted_sum(flow_strategy):
    """``total = l1_self + 10*l_trans + 5*l_anat + kl``.

    The weights are hardcoded in the strategy, so a silent change to any of them
    reweights the objective for every disentangled-VAE arm with no config diff to
    show for it (pitfall #13b).
    """
    img_64 = torch.randn(2, 1, 16, 16)
    img_3t = torch.randn(2, 1, 16, 16)

    losses = flow_strategy._compute_losses_impl(img_64, img_3t, epoch=0)

    expected = losses["l1_self"] + 10.0 * losses["l_trans"] + 5.0 * losses["l_anat"] + losses["kl"]
    assert torch.allclose(losses["g_total_loss"], expected)


def test_each_image_is_encoded_once_per_step(flow_strategy):
    """The swap decodes the content code the reconstruction already used."""
    gen = flow_strategy.env.generator
    calls = []
    gen.conv.register_forward_hook(lambda _m, i, _o: calls.append(i[0]))
    gen.encode_content = lambda x: pytest.fail("the content is encoded a second time")
    a, b = torch.randn(2, 1, 16, 16), torch.randn(2, 1, 16, 16)
    losses = flow_strategy._compute_losses_impl(a, b, epoch=0)
    assert len(calls) == 3  # two encodes, one decode of the swap
    z_a, z_b = gen.conv(a), gen.conv(b)
    torch.testing.assert_close(losses["l_anat"], ((z_a - z_b) ** 2).mean())


def test_kl_weight_is_the_declared_weight_exactly(flow_strategy):
    """A declared weight of 1.0 is used as declared, not swapped for another value."""
    img = torch.randn(2, 1, 16, 16)

    flow_strategy._live_loss_weight = lambda name: 0.1
    kl_small = flow_strategy._compute_losses_impl(img, img, epoch=0)["kl"].clone()
    flow_strategy._live_loss_weight = lambda name: 1.0
    kl_large = flow_strategy._compute_losses_impl(img, img, epoch=0)["kl"]

    assert torch.allclose(kl_large, kl_small * 10.0, rtol=1e-4)


def test_the_translation_perceptual_term_is_weighted_by_w_perceptual_alone(flow_strategy):
    """A listed perceptual loss reaches both self-reconstructions, never the translation computer."""
    seen: list[set[str]] = []
    compute = flow_strategy.loss_computer.compute

    def spy(**kwargs):
        seen.append(set(kwargs["losses_dict"]))
        return compute(**kwargs)

    flow_strategy.loss_computer.compute = spy
    calls: list[int] = []

    def perceptual(pred, target):
        calls.append(1)
        return (pred - target).abs().mean()

    flow_strategy.env.losses = {"perceptual": perceptual}
    x, y = torch.rand(2, 1, 16, 16), torch.rand(2, 1, 16, 16)
    flow_strategy._compute_losses_impl(x, y, epoch=0)
    assert seen == [{"perceptual"}, {"perceptual"}, set()]
    assert len(calls) == 1  # the strategy's own weighted term
    assert set(flow_strategy.env.losses) == {"perceptual"}  # the shared dict is not consumed


def test_perceptual_failure_is_not_swallowed(flow_strategy):
    def _boom(a, b):
        raise RuntimeError("perceptual backbone failed")

    flow_strategy.env.losses = {"perceptual": _boom}
    img = torch.randn(2, 1, 16, 16)
    with pytest.raises(RuntimeError, match="perceptual backbone failed"):
        flow_strategy._compute_losses_impl(img, img, epoch=0)


def test_paired_field_source_refuses_a_missing_target(flow_strategy):
    """paired_field_stamps has no self-recon fallback: a row without its target raises."""
    from spectramr.infrastructure.training.strategies.disentangled_vae_physics import PhysicsAxis

    flow_strategy._physics = PhysicsAxis("paired_field_stamps")
    with pytest.raises(ValueError, match="target image"):
        flow_strategy._compute_losses_impl(torch.randn(2, 1, 16, 16), None, epoch=0)


def test_generator_without_the_contract_api_is_rejected(flow_strategy):
    """Guards the same TypeError the contract suite pins, through this fixture."""
    flow_strategy.env.generator = torch.nn.Conv2d(1, 1, 3, padding=1)

    with pytest.raises(TypeError, match=r"requires a generator.*encode_content"):
        flow_strategy._compute_losses_impl(
            torch.randn(2, 1, 16, 16), torch.randn(2, 1, 16, 16), epoch=0
        )


# ── validation_step ───────────────────────────────────────────────────────
#
# Previously skipped as "genuine coverage lives in
# tests/integration/test_disentangled_vae_validation.py" — a file that does not
# exist, so nothing covered this at all. The metrics computer is what the old
# MagicMock fixture choked on and it has its own suite; substituting a stub for
# it leaves the part that belongs here: that validation grades the CROSS-DOMAIN
# synthesis (encode_content -> decode with the 3T physics vector), not the plain
# self-reconstruction. Grading the wrong tensor is pitfall #18, and it is
# invisible in the metric values themselves.


@pytest.fixture
def val_strategy(flow_strategy):
    captured = {}

    class _Computer:
        def compute(self, pred, target):
            captured["pred"] = pred
            captured["target"] = target
            return {"psnr": torch.tensor(31.5)}

    flow_strategy._get_validation_metrics_computer = lambda cfg: _Computer()
    flow_strategy.captured = captured
    return flow_strategy


def test_validation_step_returns_val_prefixed_floats(val_strategy):
    img_64 = torch.randn(2, 1, 16, 16)
    img_3t = torch.randn(2, 1, 16, 16)

    metrics = val_strategy.validation_step({"input": img_64, "target": img_3t}, img_64, img_3t)

    assert metrics["val_psnr"] == pytest.approx(31.5)
    assert all(isinstance(v, float) for v in metrics.values())


def test_validation_grades_the_cross_domain_synthesis(val_strategy):
    """The graded prediction must be ``decode(encode_content(img_64), phys_3T)``
    and the reference must be the 3T target — not the 64mT input."""
    img_64 = torch.randn(2, 1, 16, 16)
    img_3t = torch.randn(2, 1, 16, 16)

    val_strategy.validation_step({"input": img_64, "target": img_3t}, img_64, img_3t)

    gen = val_strategy.env.generator
    expected = gen.decode(gen.encode_content(img_64), None)
    assert torch.allclose(val_strategy.captured["pred"], expected)
    assert torch.equal(val_strategy.captured["target"], img_3t)


def test_validation_step_puts_the_generator_in_eval_mode(val_strategy):
    """A VAE validated in train mode samples the latent instead of using mu,
    which makes every validation number noisy for a reason no config records."""
    val_strategy.env.generator.train()
    img = torch.randn(2, 1, 16, 16)

    val_strategy.validation_step({"input": img, "target": img}, img, img)

    assert not val_strategy.env.generator.training


# --------------------------------------------------------------------------- #
# The train-metric iteration seam (#1937)
#
# ``_compute_losses_impl`` held TWO answers to one question, 75 lines apart: line 258
# resolved a live ``iteration = int(kwargs.get("iteration", 0) or 0)`` and fed it to all
# three ``loss_computer.compute`` calls, while the metric throttle at line 333 read
# ``kwargs.get("step", 0)``. The training loop passes ``iteration=`` and never
# ``step=``, so the second was a constant 0 and ``0 % interval == 0`` for every
# interval -- the host-syncing metrics were recomputed on every step while the loss
# schedule advanced correctly. One invariant, two owners (non-negotiable 17).
#
# The metric read is now ``resolve_loop_iteration(self)``, the elected owner. These
# tests pin BOTH halves, so a future edit cannot fix one and re-freeze the other.
# --------------------------------------------------------------------------- #

from types import SimpleNamespace  # noqa: E402

import torch.nn as nn  # noqa: E402

from spectramr.infrastructure.training.loop_state import LoopState  # noqa: E402

_LIVE_ITERATION = 1337


class _TupleVAE(nn.Module):
    """The generator contract this strategy checks for: 3-tuple + content codec."""

    def forward(self, img, phys, return_content=False):
        out = (img, torch.zeros(img.shape[0], 4), torch.zeros(img.shape[0], 4))
        return (*out, img) if return_content else out

    def encode_content(self, img):
        return img

    def decode(self, z, phys):
        return z


def _dvae_with_spy(iteration: int):
    s = DisentangledVAETrainingStrategy.__new__(DisentangledVAETrainingStrategy)
    s.env = SimpleNamespace(generator=_TupleVAE(), losses={})
    s.config = SimpleNamespace(training=SimpleNamespace(kl_anneal_end=10))
    s._loss_dict_reuse = {}
    s.loop_state = LoopState(iteration=iteration, epoch=1)
    s._anatomy_criterion = lambda a, b: torch.zeros(())
    s._term_weights = {"w_translation": 10.0, "w_anatomy": 5.0, "w_perceptual": 0.1}
    s._live_loss_weight = lambda name: 1.0
    compute_iters: list[int] = []

    def _compute(**kw):
        compute_iters.append(kw["iteration"])
        return SimpleNamespace(total=torch.zeros((), requires_grad=True), components={})

    s.loss_computer = SimpleNamespace(compute=_compute)
    metric_steps: list[int] = []

    def _spy(pred, target, config, current_step):
        metric_steps.append(current_step)
        return {}

    s._compute_training_metrics = _spy
    return s, metric_steps, compute_iters


@pytest.mark.unit
def test_train_metrics_receive_the_live_iteration_not_a_frozen_zero() -> None:
    dvae, metric_steps, _ = _dvae_with_spy(_LIVE_ITERATION)
    x = torch.rand(2, 1, 8, 8)
    dvae._compute_losses_impl(input_batch=x, target_batch=x, epoch=1)
    assert metric_steps == [_LIVE_ITERATION], (
        "the metric throttle must be fed the live loop iteration; frozen at 0 it "
        "recomputed SSIM/PSNR on every step (pitfall #16, #1937)"
    )


@pytest.mark.unit
def test_the_loss_schedule_and_the_metric_throttle_now_agree() -> None:
    """The NN17 half: both readers of "which iteration is it" must return the same value.

    The loop supplies ``iteration=``; the metric read resolves it from ``loop_state``.
    Divergence here is what the defect looked like.
    """
    dvae, metric_steps, compute_iters = _dvae_with_spy(_LIVE_ITERATION)
    x = torch.rand(2, 1, 8, 8)
    dvae._compute_losses_impl(input_batch=x, target_batch=x, epoch=1, iteration=_LIVE_ITERATION)
    assert compute_iters == [_LIVE_ITERATION] * 3, compute_iters
    assert metric_steps == [_LIVE_ITERATION]
    assert set(compute_iters) == set(metric_steps), "two owners disagreed about the iteration"


class _TissueVAE(_TinyVAE):
    """A tissue_params-mode generator: returns a dict of maps, not an image."""

    def forward(self, x, phys, return_content=False):
        out, *rest = super().forward(x, phys, return_content)
        return ({"rho": out}, *rest)


def test_tissue_dict_output_is_refused(flow_strategy):
    """The dict used to reach the loss, which graded its first tensor (#2606)."""
    flow_strategy.env.generator = _TissueVAE()
    x = torch.randn(2, 1, 16, 16)
    with pytest.raises(TypeError, match="tissue-parameter dict"):
        flow_strategy._compute_losses_impl(x, x, epoch=0)


def test_validation_metric_failure_propagates(val_strategy):
    """A swallowed failure left val_psnr unemitted and early stopping blind (#2606)."""
    from types import SimpleNamespace

    def _boom(pred, target):
        raise RuntimeError("metric exploded")

    val_strategy._get_validation_metrics_computer = lambda cfg: SimpleNamespace(compute=_boom)
    x = torch.randn(2, 1, 16, 16)
    with pytest.raises(RuntimeError, match="metric exploded"):
        val_strategy.validation_step({"input": x, "target": x}, x, x)


# ── 32a and its deterministic twin: one knob, the VAE posterior ───────────

_ARM_32A = "experiments/inprogress/vae_latent/experiment_32a_vae_ulf_to_hf_paired_{}.yaml"


def _arm_32a(variant: str):
    """Declared model kwargs and KL weight, through the production resolvers."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
    from spectramr.infrastructure.builders.generator_kwargs_sweep import apply_model_field_sweep
    from spectramr.models.losses.weights import build_loss_weight_table, resolve_loss_weight

    cfg = TrainingSettings.from_yaml(_ARM_32A.format(variant))
    kwargs = apply_model_field_sweep(resolve_generator_kwargs(cfg, device="cpu"), cfg).kwargs
    return kwargs, resolve_loss_weight(build_loss_weight_table(cfg.losses), "kl", iteration=0)


@pytest.mark.parametrize(("variant", "use_vae"), [("CORRECTED", True), ("deterministic", False)])
def test_32a_use_vae_reaches_the_built_model(variant, use_vae):
    """Build only, through GeneratorBuilder: the factory's kwarg filtering keeps the knob."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
    from spectramr.infrastructure.builders.leaf.model_builders import GeneratorBuilder

    cfg = TrainingSettings.from_yaml(_ARM_32A.format(variant))
    builder = (
        GeneratorBuilder(cfg, "cpu")
        .with_architecture(cfg.model.model_type)
        .with_input_channels(cfg.model.in_channels)
        .with_output_channels(cfg.model.out_channels)
    )
    for key, value in resolve_generator_kwargs(cfg, device="cpu").items():
        builder.with_parameter(key, value)
    model = builder.validate().build()
    assert model.use_vae is use_vae
    assert model.enc_s.use_vae is use_vae


@pytest.mark.parametrize(
    ("variant", "use_vae", "lambda_kl"),
    [("CORRECTED", True, 1.0e-4), ("deterministic", False, 0.0)],
)
def test_32a_arms_differ_only_in_the_vae_posterior(variant, use_vae, lambda_kl):
    """The registry-built model samples its style code in training only in the treatment."""
    from spectramr.models.generators.disentangled_mri import PHYSICS_VECTOR_DIM
    from spectramr.models.registry import get_model_class

    kwargs, weight = _arm_32a(variant)
    assert kwargs["use_vae"] is use_vae
    assert weight == pytest.approx(lambda_kl)

    torch.manual_seed(0)
    model = get_model_class("disentangled_mri")(
        dim=8, num_res=1, latent_dim=kwargs["latent_dim"], use_vae=kwargs["use_vae"]
    ).train()
    img = torch.rand(2, 1, 16, 16)
    phys = torch.rand(2, PHYSICS_VECTOR_DIM)
    first, second = model(img, phys)[0], model(img, phys)[0]
    assert (not torch.equal(first, second)) is use_vae


def test_kl_weight_on_a_deterministic_latent_raises(flow_strategy):
    flow_strategy.env.generator.use_vae = False
    img = torch.randn(2, 1, 16, 16)
    with pytest.raises(ValueError, match="deterministic latent"):
        flow_strategy._compute_losses_impl(img, img, epoch=0)


def test_zero_kl_weight_on_a_deterministic_latent_trains_no_kl(flow_strategy):
    flow_strategy.env.generator.use_vae = False
    flow_strategy._live_loss_weight = lambda name: 0.0
    img = torch.randn(2, 1, 16, 16)
    assert float(flow_strategy._compute_losses_impl(img, img, epoch=0)["kl"]) == 0.0


def test_32a_treatment_learns_its_style_posterior_variance(flow_strategy):
    """Production loss path: the KL reaches the logvar head and one step moves logvar off 0."""
    from spectramr.models.generators.disentangled_mri import PHYSICS_VECTOR_DIM
    from spectramr.models.registry import get_model_class

    torch.manual_seed(0)
    model = get_model_class("disentangled_mri")(dim=8, num_res=1, latent_dim=16, use_vae=True).train()
    flow_strategy.env.generator = model
    flow_strategy._live_loss_weight = lambda name: 1.0e-4
    img = torch.rand(2, 1, 16, 16)
    losses = flow_strategy._compute_losses_impl(img, img, epoch=0)
    losses["g_total_loss"].backward()
    head = model.phys_to_style_logvar
    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0
    torch.optim.SGD(head.parameters(), lr=1.0).step()
    _, _, logvar = model(img, torch.rand(2, PHYSICS_VECTOR_DIM))
    assert logvar.abs().sum() > 0


def test_term_weights_default_to_the_legacy_values_and_are_declarable() -> None:
    from pydantic import ValidationError

    from spectramr.config.schemas.training.disentangled_vae import DisentangledVAEConfig

    block = DisentangledVAEConfig()
    assert (block.w_translation, block.w_anatomy, block.w_perceptual) == (10.0, 5.0, 0.1)
    assert DisentangledVAEConfig(w_anatomy=1.0).w_anatomy == 1.0
    with pytest.raises(ValidationError):
        DisentangledVAEConfig(w_translation=-1.0)


@pytest.mark.parametrize("variant", ["CORRECTED", "deterministic"])
def test_32a_infers_through_the_declared_vae_family(variant):
    """The declaration, not the generator name, routes 32a; training resolves as before."""
    from spectramr.config.schemas.training.disentangled_vae import DisentangledVAEConfig
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.strategy_factory import (
        TrainingStrategyFactory,
        paradigm_of,
    )
    from spectramr.pipelines.infer import _resolve_inference_paradigm

    cfg = TrainingSettings.from_yaml(_ARM_32A.format(variant))
    assert _resolve_inference_paradigm(cfg) == "vae"
    assert TrainingStrategyFactory().get_strategy_class(cfg) is DisentangledVAETrainingStrategy
    assert paradigm_of(cfg) == "vae"
    block = cfg.training.disentangled_vae
    unset = {"inference_family"}
    assert block.model_dump(exclude=unset) == DisentangledVAEConfig().model_dump(exclude=unset)

    undeclared = cfg.model_copy(
        update={"training": cfg.training.model_copy(update={"disentangled_vae": None})}
    )
    assert _resolve_inference_paradigm(undeclared) == "disentangled"


def test_the_step_runs_through_the_engine() -> None:
    from spectramr.infrastructure.training.strategies.disentangled_vae_strategy import (
        DisentangledVAETrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.engine.step import compute_step_losses

    assert DisentangledVAETrainingStrategy._compute_losses_impl is compute_step_losses
