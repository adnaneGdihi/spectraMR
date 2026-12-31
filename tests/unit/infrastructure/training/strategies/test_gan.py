"""Regression: GANTrainingStrategy.train_step must thread the LIVE iteration.

Review finding (2026-07-01): ``train_step`` declares an explicit ``iteration``
parameter, so the training loop's ``strategy.train_step(..., iteration=iteration)``
call binds the real value to that parameter and leaves ``**kwargs`` empty. The
old ``iteration = kwargs.get("iteration", kwargs.get("step", 0))`` therefore
clobbered the correct value back to 0, silently degrading the R1-regularization
cadence (``UnifiedGANLossComputer._should_apply_r1``) from
every-``r1_interval``-iterations to every step of every ``r1_interval``-th epoch.

The fix reads the loop_state seam (``resolve_loop_iteration``) — the same source
already used elsewhere in the file — so the live iteration reaches the
discriminator/generator loss closures.
"""

from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

from spectramr.infrastructure.training.loop_state import LoopState  # noqa: E402
from spectramr.infrastructure.training.strategies import gan as gan_mod  # noqa: E402
from spectramr.infrastructure.training.strategies.gan import (  # noqa: E402
    GANTrainingStrategy,
)


def test_train_step_uses_live_loop_iteration(monkeypatch: pytest.MonkeyPatch) -> None:
    # One discriminator update per step keeps the loop deterministic.
    monkeypatch.setattr(gan_mod, "_resolve_disc_updates", lambda cfg, *, iteration: 1)

    strategy = object.__new__(GANTrainingStrategy)
    strategy.adapter_chains = {}  # set by BaseTrainingStrategy.__init__ in production
    strategy._step_counter = 0
    strategy.config = MagicMock()
    strategy.loop_state = LoopState(iteration=42)

    env = MagicMock()
    env.discriminator = MagicMock()
    env.generator = MagicMock()
    env.losses = {}
    strategy.env = env


    captured: dict[str, int] = {}

    def _capture_disc(inp, tgt, disc, epoch, iteration, losses):  # noqa: ANN001
        captured["disc_iteration"] = iteration
        return lambda: {}

    def _capture_gen(inp, tgt, disc, epoch, iteration):
        captured["gen_iteration"] = iteration
        return lambda: {}

    strategy._train_discriminator_step = _capture_disc
    strategy._train_generator_step = _capture_gen

    inp = torch.zeros(2, 1, 8, 8)
    tgt = torch.zeros(2, 1, 8, 8)
    # Pass a bogus iteration= keyword: it binds to the named parameter and must
    # be IGNORED in favour of the loop_state seam (the exact bug being fixed).
    strategy.train_step(None, 0, input_batch=inp, target_batch=tgt, iteration=999)

    assert captured["disc_iteration"] == 42, "R1 gate must see the live iteration"
    assert captured["gen_iteration"] == 42


# --- #707: the per-step metrics accessor must not sync the GPU ---------------


def test_get_last_metrics_does_not_sync_the_gpu(no_gpu_sync):
    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy

    no_gpu_sync(GANTrainingStrategy.get_last_metrics)


# --- the strategy must not score the critic itself ---------------------------
#
# ``_train_generator_step`` / ``_train_discriminator_step`` used to guard the
# loss-computer hooks with ``hasattr(...) else None`` and, on the None branch,
# feed the critic themselves. That branch was unreachable -- ``setup_adversarial``
# installs ``UnifiedGANLossComputer`` unconditionally and it defines both hooks --
# but while it existed it was a second, divergent critic feed (this file
# realified a complex fake, ``AdversarialMixin`` handed it over raw), and with no
# critic it silently replaced the adversarial objective with plain L1 (NN3).


def _critic_calls_in(func) -> list[int]:
    """Lines where ``func`` CALLS the critic rather than delegating it.

    AST, not source text: a comment or docstring naming ``discriminator(`` must
    not be able to satisfy -- or break -- this pin.
    """
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in {"discriminator", "critic"}:
            hits.append(node.lineno)
        elif isinstance(fn, ast.Attribute) and fn.attr in {
            "discriminator",
            "discriminator_model",
        }:
            hits.append(node.lineno)
    return hits


def test_generator_step_delegates_the_critic_instead_of_scoring_it():
    assert _critic_calls_in(GANTrainingStrategy._train_generator_step) == []


def test_discriminator_step_delegates_the_critic_instead_of_scoring_it():
    assert _critic_calls_in(GANTrainingStrategy._train_discriminator_step) == []


def test_the_installed_computer_defines_the_hooks_the_steps_now_call_unguarded():
    """What licenses deleting the guards: the computer always has both hooks."""
    from spectramr.models.losses.computers.unified_gan import UnifiedGANLossComputer

    assert hasattr(UnifiedGANLossComputer, "compute_generator_loss")
    assert hasattr(UnifiedGANLossComputer, "compute_discriminator_loss")


def test_every_gan_subclass_reaches_the_unconditional_setup_that_installs_it():
    """The guards were dead only because no subclass bypasses ``setup_adversarial``.

    A subclass that overrode ``_setup_strategy_specific_components`` without
    calling it would install a different computer and hit the deleted branch, so
    this is the precondition, not a restatement of the fix.
    """
    import inspect

    from spectramr.infrastructure.training.strategies.betavaegan_strategy import (
        BetaVAEGANStrategy,
    )
    from spectramr.infrastructure.training.strategies.progressive_gan_strategy import (
        ProgressiveGANStrategy,
    )

    for cls in (GANTrainingStrategy, BetaVAEGANStrategy, ProgressiveGANStrategy):
        src = inspect.getsource(cls._setup_strategy_specific_components)
        assert "setup_adversarial(" in src, cls.__name__


def test_validation_scores_the_critic_in_the_domain_it_was_trained_on():
    """#1921: the D and G steps convert the critic's input through the loss
    computer's ``_to_critic``; validation fed ``disc(target)`` raw, so a k-space
    generator's critic was trained on images and scored on k-space."""
    import types

    import torch
    from torch import nn

    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy

    seen: list[str] = []

    class _Computer:
        def _to_critic(self, x):
            seen.append("converted")
            return x * 0.0

    class _Critic(nn.Module):
        def forward(self, x):
            assert torch.count_nonzero(x) == 0, "critic saw an unconverted tensor"
            return x.mean(dim=(1, 2, 3))

    gen = nn.Conv2d(1, 1, 1)
    s = object.__new__(GANTrainingStrategy)
    s.env = types.SimpleNamespace(generator=gen, discriminator=_Critic())
    s.loss_computer = _Computer()
    s.config = types.SimpleNamespace(
        training=types.SimpleNamespace(enforce_output_range=False),
        validation=types.SimpleNamespace(
            scoring=types.SimpleNamespace(enable_image_metrics=False),
            loader=types.SimpleNamespace(chunk_size=64),
        ),
    )
    s._log_validation_images_to_tensorboard = lambda **_: None
    s.__dict__["generator_model"] = gen
    s.adapter_chains = {}
    x = torch.rand(2, 1, 8, 8) + 0.1
    out = s.validation_step(x, x.clone())
    assert seen == ["converted", "converted"]
    assert {"real_score", "fake_score"} <= out.keys()
    # The per-case recorder and metric sink drop anything that is not a Python number.
    assert type(out["real_score"]) is float and type(out["fake_score"]) is float


def test_validation_grades_against_the_chained_target():
    """train_step applies ``pre_loss_target``; validation scored the raw target instead."""
    import types

    import torch
    from torch import nn

    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy

    graded: list[torch.Tensor] = []
    gen = nn.Identity()
    s = object.__new__(GANTrainingStrategy)
    s.env = types.SimpleNamespace(generator=gen, discriminator=None)
    s.config = types.SimpleNamespace(
        training=types.SimpleNamespace(enforce_output_range=False),
        validation=types.SimpleNamespace(
            scoring=types.SimpleNamespace(enable_image_metrics=True),
            loader=types.SimpleNamespace(chunk_size=64),
        ),
    )
    s._metric_transform_views = lambda pred, target, cfg: types.SimpleNamespace(
        compute=lambda computer: graded.append(target.clone()) or {}
    )
    s._get_validation_metrics_computer = lambda cfg: None
    s._log_validation_images_to_tensorboard = lambda **_: None
    s.__dict__["generator_model"] = gen
    s.adapter_chains = {"pre_loss_target": [lambda t: t + 1.0]}
    x = torch.rand(2, 1, 8, 8)
    s.validation_step(x, x.clone())
    assert torch.equal(graded[0], x + 1.0)


# --- vendor_aware_translation: the batch's ids reach the generator ------------


def test_train_step_hands_a_conditioned_generator_the_batchs_ids(monkeypatch) -> None:
    monkeypatch.setattr(gan_mod, "_resolve_disc_updates", lambda cfg, *, iteration: 1)

    class _Gen(torch.nn.Module):
        def forward(self, x, *, contrast_idx=None, vendor_id=None):
            return x

    strategy = object.__new__(GANTrainingStrategy)
    strategy.adapter_chains = {}  # set by BaseTrainingStrategy.__init__ in production
    strategy._step_counter = 0
    strategy.config = MagicMock()
    strategy.loop_state = LoopState(iteration=0)
    strategy.env = MagicMock(generator=_Gen(), losses={})
    strategy._train_discriminator_step = lambda *a: (lambda: {})
    strategy._train_generator_step = lambda *a: (lambda: {})
    batch = {"vendor_id": torch.tensor([1, 0]), "contrast_idx": torch.tensor([0, 1])}
    x = torch.zeros(2, 1, 8, 8)
    strategy.train_step(batch, 0, input_batch=x, target_batch=x)
    assert strategy._gen_conditioning["vendor_id"].tolist() == [1, 0]
    assert strategy._gen_conditioning["contrast_idx"].tolist() == [0, 1]


def test_the_gan_family_declares_the_stamped_count_where_the_step_forwards_it():
    """A subclass that keeps the generator step forwards the computer's keys; one that replaces it does not."""
    from spectramr.infrastructure.training.strategies.betavaegan_strategy import BetaVAEGANStrategy
    from spectramr.infrastructure.training.strategies.field_cocycle_strategy import (
        FieldCocycleTranslationStrategy,
    )
    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy
    from spectramr.infrastructure.training.strategies.heteroscedastic_gan_strategy import (
        HeteroscedasticGANStrategy,
    )
    from spectramr.infrastructure.training.strategies.progressive_gan_strategy import (
        ProgressiveGANStrategy,
    )

    for cls in (GANTrainingStrategy, BetaVAEGANStrategy, HeteroscedasticGANStrategy, ProgressiveGANStrategy):
        assert cls.forwards_loss_components is True
        assert cls._train_generator_step.__qualname__.split(".")[0] in {
            "GANTrainingStrategy",
            "BetaVAEGANStrategy",  # delegates to super()
        }
    assert FieldCocycleTranslationStrategy.forwards_loss_components is False


# --- the declared losses reach the generator objective ------------------------


def test_generator_step_forwards_the_declared_losses() -> None:
    """``train_step`` had ``env.losses`` and the closure never passed it on."""
    strategy = object.__new__(GANTrainingStrategy)
    strategy.config = MagicMock()
    strategy.loop_state = LoopState(iteration=0)
    strategy._last_step_metrics = {}
    strategy._compute_training_metrics = lambda **_: {}
    env = MagicMock()
    env.generator = lambda x, **_: x * 1.0
    strategy.env = env
    seen: dict = {}

    def _record(**kwargs):
        seen.update(kwargs)
        return MagicMock(total=torch.zeros(()), components={})

    strategy.loss_computer = MagicMock(compute_generator_loss=_record)
    declared = env.losses = {"mse": torch.nn.MSELoss()}

    closure = strategy._train_generator_step(
        torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4), torch.nn.Identity(), 0, 0
    )
    closure()

    assert seen["losses_dict"] == declared


# --- lazy R1 counts critic updates, derived from the iteration -----------------


def _gan_config(disc_updates: int, interval: int):
    from types import SimpleNamespace

    gan = SimpleNamespace(disc_updates=disc_updates, disc_update_interval=interval)
    return SimpleNamespace(losses=SimpleNamespace(gan=gan))


def test_one_critic_update_per_iteration_indexes_by_the_iteration() -> None:
    """The sense_bridge_critic arms (1, 1) must keep their R1 phase exactly."""
    cfg = _gan_config(1, 1)
    assert [list(gan_mod._critic_step_indices(cfg, i, 1)) for i in range(65)] == [
        [i] for i in range(65)
    ]


def test_critic_step_indices_count_every_update() -> None:
    assert list(gan_mod._critic_step_indices(_gan_config(2, 1), 3, 2)) == [6, 7]
    # disc_update_interval 20: iterations 0 and 20 update; 21 follows two updates.
    assert list(gan_mod._critic_step_indices(_gan_config(1, 20), 20, 1)) == [1]
    assert list(gan_mod._critic_step_indices(_gan_config(1, 20), 21, 0)) == []


def test_train_step_hands_each_critic_closure_its_own_step(monkeypatch) -> None:
    monkeypatch.setattr(gan_mod, "_resolve_disc_updates", lambda cfg, *, iteration: 2)

    strategy = object.__new__(GANTrainingStrategy)
    strategy.adapter_chains = {}
    strategy._step_counter = 0
    strategy.loop_state = LoopState(iteration=5)
    env = MagicMock()
    env.config = _gan_config(2, 1)
    env.losses = {}
    strategy.env = env
    steps: list[int] = []

    def _capture_disc(inp, tgt, disc, epoch, iteration, losses):
        steps.append(strategy._critic_step)
        return lambda: {}

    strategy._train_discriminator_step = _capture_disc
    strategy._train_generator_step = lambda *a: lambda: {}

    strategy.train_step(
        None, 0, input_batch=torch.zeros(1, 1, 4, 4), target_batch=torch.zeros(1, 1, 4, 4)
    )

    assert steps == [10, 11]


# --- critic diagnostics reach the training CSV (rule 16) ----------------------


class _ConstantCritic(torch.nn.Module):
    """A real conv critic whose bias dominates, so every patch scores ``+big``."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 1, 3)
        with torch.no_grad():
            self.conv.weight.mul_(1e-3)
            self.conv.bias.fill_(50.0)

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        return self.conv(x)


def _gan_strategy(gan: dict, critic: torch.nn.Module) -> GANTrainingStrategy:
    """The real setup, computer and loss stack around a tiny generator and critic."""
    from types import SimpleNamespace

    from spectramr.config.settings import TrainingSettings
    from tests.fixtures.run_losses import director_losses

    settings = TrainingSettings.settings_from_dict(
        {
            "model": {"model_type": "unet"},
            "data": {"dataset_type": "synthetic"},
            "optimization": {},
            "logging": {},
            "losses": {
                "policy": {"output_domain": "image"},
                "image_losses": [{"name": "l1", "weight": 1.0}],
                "gan": {"enable_adversarial": True, "lambda_adv": 1.0, **gan},
            },
        }
    )
    gen = torch.nn.Conv2d(1, 1, 1)
    env = SimpleNamespace(
        config=settings,
        generator=gen,
        discriminator=critic,
        losses=director_losses(settings),
        opt_g=torch.optim.SGD(gen.parameters(), lr=0.01),
        opt_d=torch.optim.SGD(critic.parameters(), lr=0.01),
    )
    strategy = object.__new__(GANTrainingStrategy)
    strategy.env, strategy.config = env, settings
    strategy.device = torch.device("cpu")
    strategy.logging_service = MagicMock()
    strategy.adapter_chains = {}
    strategy.loop_state = LoopState(iteration=0)
    strategy._setup_strategy_specific_components()
    return strategy


def _run_critic_steps(strategy: GANTrainingStrategy, steps: int) -> None:
    """``train_step`` and the trainer's part of each critic config: closure, backward, step."""
    torch.manual_seed(0)
    for _ in range(steps):
        x = torch.randn(2, 1, 8, 8)
        for config in strategy.train_step(None, 0, input_batch=x, target_batch=x.clone()):
            if config["name"] == "discriminator":
                config["optimizer"].zero_grad(set_to_none=True)
                config["closure"]().backward()
                config["optimizer"].step()


def _csv_row(strategy, tmp_path) -> dict[str, str]:
    """One logged step through the loop's header resolver, fused transfer and CSV sink."""
    import csv

    from spectramr.pipelines.training.loop import csv_columns as loop_csv_columns
    from spectramr.pipelines.training.loop import csv_rows as loop_csv_rows

    columns = loop_csv_columns.resolve_producer_declared_columns(strategy)
    history = {"d_total_loss": torch.tensor(1.0)}
    scalars, _ = loop_csv_rows.host_logged_scalars(history, strategy, drain_windows=True)
    fieldnames = ["iteration", "epoch", *sorted({"d_total_loss", *columns})]
    sink = loop_csv_rows._CsvRowSink(tmp_path / "training_metrics.csv", fieldnames)
    sink.write({"iteration": 2, "epoch": 0, **scalars})
    sink.close()
    with open(tmp_path / "training_metrics.csv", newline="") as fh:
        (row,) = list(csv.DictReader(fh, fieldnames=fieldnames))
    return {k: v for k, v in row.items() if v is not None}


def test_a_constant_critic_reaches_the_csv_at_half_accuracy(tmp_path) -> None:
    strategy = _gan_strategy({"gan_loss_type": "vanilla"}, _ConstantCritic())
    assert "d_acc" in strategy.declared_metric_keys()
    assert "gp_norm" not in strategy.declared_metric_keys()
    _run_critic_steps(strategy, 2)
    row = _csv_row(strategy, tmp_path)
    # Every real patch and every fake patch is called real: (1 + 0) / 2.
    assert float(row["d_acc"]) == 0.5
    assert "gp_norm" not in row


def test_a_wgan_gp_arm_reports_the_penalty_norm_and_no_accuracy(tmp_path) -> None:
    gan = {"gan_loss_type": "wgan-gp", "enable_gradient_penalty": True, "lambda_gp": 10.0}
    strategy = _gan_strategy(gan, _ConstantCritic())
    assert "gp_norm" in strategy.declared_metric_keys()
    assert "d_acc" not in strategy.declared_metric_keys()
    _run_critic_steps(strategy, 2)
    row = _csv_row(strategy, tmp_path)
    assert "d_acc" not in row
    # The input gradient of a 1e-3-weight conv: positive and far below the target of 1.
    assert 0.0 < float(row["gp_norm"]) < 1.0


def test_an_eval_mode_critic_records_nothing() -> None:
    strategy = _gan_strategy({"gan_loss_type": "vanilla"}, _ConstantCritic())
    strategy.env.discriminator.eval()
    x = torch.randn(2, 1, 8, 8)
    for config in strategy.train_step(None, 0, input_batch=x, target_batch=x.clone()):
        if config["name"] == "discriminator":
            strategy.env.discriminator.eval()  # the closure re-enables grad, not train mode
            config["closure"]()
    assert strategy._critic_window._counts == [0]


def test_the_window_gate_matches_which_subclasses_keep_the_critic_step() -> None:
    """The window is attached exactly where ``_train_discriminator_step`` is the computer's."""
    import importlib
    import pkgutil

    import spectramr.infrastructure.training.strategies as pkg
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

    for module in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"{pkg.__name__}.{module.name}")

    def subclasses(cls):
        return {s for direct in cls.__subclasses__() for s in {direct, *subclasses(direct)}}

    keeps = {
        cls.__name__
        for cls in subclasses(GANTrainingStrategy)
        if cls._train_discriminator_step is GANTrainingStrategy._train_discriminator_step
    }
    assert {"BetaVAEGANStrategy", "HeteroscedasticGANStrategy", "ProgressiveGANStrategy"} <= keeps
    assert "FieldCocycleTranslationStrategy" not in keeps
    # The diffusion gate is "a discriminator is attached", which holds only while no
    # subclass replaces the critic step in ``train_step``.
    for cls in subclasses(DiffusionTrainingStrategy):
        assert cls.train_step is DiffusionTrainingStrategy.train_step, cls.__name__


def test_the_critic_scores_the_clamped_image_the_generator_step_scores() -> None:
    """``enforce_output_range`` bounds the fake in both adversarial steps, or in neither."""
    import types

    seen: list[torch.Tensor] = []

    def _critic_loss(*, fake, **_):
        seen.append(fake)
        return fake.sum()

    for enforced in (True, False):
        fake_self = types.SimpleNamespace(
            _critic_step=0,
            _critic_window=None,
            _gen_conditioning={},
            _last_step_metrics={},
            _split_generator_output=lambda out: (out, None),
            env=types.SimpleNamespace(generator=lambda x: torch.full_like(x, 3.0)),
            loss_computer=types.SimpleNamespace(compute_discriminator_loss=_critic_loss),
            config=types.SimpleNamespace(
                training=types.SimpleNamespace(diffusion=types.SimpleNamespace(enforce_output_range=enforced))
            ),
        )
        x = torch.zeros(1, 1, 8, 8)
        GANTrainingStrategy._train_discriminator_step(
            fake_self, x, x, torch.nn.Conv2d(1, 1, 1), 0, 0  # ty: ignore[invalid-argument-type]
        )()
    assert [float(f.max()) for f in seen] == [1.0, 3.0]
