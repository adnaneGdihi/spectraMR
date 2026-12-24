"""Regression tests for SM-001: ``AdversarialMixin``'s per-step closures must
NOT trigger a GPU->CPU sync.

Previously the ``d_closure`` / ``g_closure`` bodies stored
``float(tensor.detach())`` into ``_last_step_metrics``. ``float()`` on a CUDA
tensor calls ``__float__`` == ``.item()`` == a blocking D2H transfer, executed
on EVERY training step (NN#9 violation). The fix defers that conversion: the
closures store detached *tensors* on-device, and ``get_last_metrics()`` resolves
them to Python floats at the coarser reporting cadence.

These tests are CPU-only and mock the heavy collaborators (generator,
discriminator, loss computer) so the real closures run unchanged.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins import adversarial
from spectramr.infrastructure.training.strategies.mixins.adversarial import (
    AdversarialMixin,
)
from tests.fixtures.run_losses import director_losses














def test_no_bare_float_detach_in_metric_storage() -> None:
    """AST guard: the closure metric-storage sites must not wrap a ``.detach()``
    in ``float(...)`` (the exact D2H-sync pattern SM-001 removed)."""
    source = Path(inspect.getsourcefile(adversarial)).read_text()
    tree = ast.parse(source)

    offenders: list[int] = []
    for node in ast.walk(tree):
        # Match float(<x>.detach())
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "float"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Attribute)
            and node.args[0].func.attr == "detach"
        ):
            offenders.append(node.lineno)

    assert not offenders, (
        "float(x.detach()) (a per-step GPU->CPU sync) reintroduced at "
        f"adversarial.py lines {offenders}; defer to get_last_metrics()."
    )




# --- the mixin must not score the critic itself ------------------------------
#
# The closures used to guard both loss-computer hooks with
# ``hasattr(...) else None`` and feed the critic themselves on the None branch.
# ``setup_adversarial`` installs ``UnifiedGANLossComputer`` unconditionally and
# it defines both hooks, so that branch was unreachable -- but it was a second,
# divergent critic feed: this file handed a complex fake over raw while
# ``gan.py`` realified it first, and with no critic it silently replaced the
# adversarial objective with plain L1 (NN3). A computer missing a hook must now
# raise, naming it, rather than quietly scoring the critic a different way.








def test_the_installed_computer_defines_the_hooks_the_closures_now_call_unguarded():
    """What licenses deleting the guards: the computer always has both hooks."""
    from spectramr.models.losses.computers.unified_gan import UnifiedGANLossComputer

    assert hasattr(UnifiedGANLossComputer, "compute_generator_loss")
    assert hasattr(UnifiedGANLossComputer, "compute_discriminator_loss")
    assert "UnifiedGANLossComputer" in inspect.getsource(
        AdversarialMixin.setup_adversarial
    )


_GAN_ARM = (
    Path(__file__).resolve().parents[6] / "experiments" / "inprogress" / "gans" / "beta_vae_gan.yaml"
)


class _BanneredHost(AdversarialMixin):
    """``AdversarialMixin`` over the real banner machinery.

    ``setup_adversarial`` is annotated ``self: BaseTrainingStrategy`` throughout, so
    borrowing the two members it now depends on states that contract rather than
    re-implementing it: a stubbed banner would pass whether or not the SSOT was read.
    """

    _log_loss_objective = BaseTrainingStrategy._log_loss_objective
    _weight_table = BaseTrainingStrategy._weight_table

    def __init__(self, config: Any) -> None:
        self.device = torch.device("cpu")
        self.config = config
        self.env = SimpleNamespace(config=config, losses=director_losses(config))
        self.state = SimpleNamespace(config=config, model_type="beta_vae_gan")
        self.logged: list[str] = []

        def _record(message: str, *_a: Any, **_k: Any) -> None:
            # The helpers on this path log with keyword arguments, so a bare
            # ``list.append`` spy raises before the assertion is ever reached.
            self.logged.append(message)

        self.logging_service = SimpleNamespace(
            log_info=_record, log_warning=_record, log_debug=_record
        )


@pytest.fixture
def gan_arm_config():
    from spectramr.config.settings import TrainingSettings

    assert _GAN_ARM.exists(), f"missing experiment config: {_GAN_ARM}"
    return TrainingSettings.from_yaml(str(_GAN_ARM))


@pytest.mark.unit
class TestSetupAnnouncesTheObjective:
    """#1918/#1919: the adversarial family must announce what it optimizes, read
    from the loss-weight SSOT — the same wiring ``DiffusionTrainingStrategy`` got
    in #1964. Before this change ``setup_adversarial`` printed nothing at all."""

    def test_setup_adversarial_calls_the_banner(self) -> None:
        """Non-negotiable 16: defining the helper is the easy half — the production
        setup path has to call it."""
        tree = ast.parse(textwrap.dedent(inspect.getsource(AdversarialMixin.setup_adversarial)))
        calls = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert "_log_loss_objective" in calls

    def test_the_banner_reaches_the_logger(self, gan_arm_config) -> None:
        """Observed, not inferred: drive the real ``setup_adversarial`` and read the spy."""
        host = _BanneredHost(gan_arm_config)
        host.setup_adversarial()

        assert host.logged, "setup printed no banner — the state this change removes"
        assert host.logged[0].startswith("[_BanneredHost] Configured Losses (")
        assert not host.logged[0].startswith("[_BanneredHost] Configured Losses (0)")

    def test_the_banner_reports_the_declared_weights(self, gan_arm_config) -> None:
        """The arm declares ``losses.gan.lambda_adv: 0.1`` and ``image_losses[mse]: 1.0``;
        a resolver called at iteration 0 would print 0.0000 for the warm-up-gated
        adversarial term, so the banner must read the declared weight instead."""
        host = _BanneredHost(gan_arm_config)
        host.setup_adversarial()

        assert any("adversarial" in ln and "0.1000" in ln for ln in host.logged)
        assert any("l2" in ln and "1.0000" in ln for ln in host.logged)

    def test_the_prefix_names_the_concrete_strategy(self, gan_arm_config) -> None:
        """Four strategies reach this one setup, so a fixed prefix would make their
        banners indistinguishable in a single log."""

        class _SecondArm(_BanneredHost):
            pass

        host = _SecondArm(gan_arm_config)
        host.setup_adversarial()

        assert host.logged[0].startswith("[_SecondArm] ")
